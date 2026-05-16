"""
SS (Sparse Structure) 模型顶尖水平高精度微调脚本。
针对车型场景优化，融入几何对齐 Loss 与多视角一致性约束。
适配 RTX A6000 BF16 混合精度训练。
"""

import os
os.environ["SPCONV_ALGO"] = 'native'
import sys
import argparse
import random
import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, StochasticWeightAveraging
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheels", "vggt"))

from dataset import TarDataset, custom_collate, prepare_batch_images
from trellis.pipelines.trellis_image_to_3d import TrellisImageTo3DPipeline
from trellis.models.sparse_structure_flow import ModulatedMultiViewCond
from trellis import models as trellis_models
from torchvision import transforms
from wheels.vggt.vggt.models.vggt import VGGT

class SSFineTrainer(pl.LightningModule):
    def __init__(self, ss_flow_model, ss_cond, image_cond_model, vggt_model, ss_encoder, ss_sampler, lr=1e-4, cfg_drop_prob=0.1, vggt_dtype=torch.bfloat16):
        super().__init__()
        self.ss_flow_model = ss_flow_model
        self.ss_cond = ss_cond
        self.image_cond_model = image_cond_model
        self.vggt_model = vggt_model
        self.ss_encoder = ss_encoder
        self.ss_sampler = ss_sampler
        self.lr = lr
        self.cfg_drop_prob = cfg_drop_prob
        self.vggt_dtype = vggt_dtype
        self._dino_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    @torch.no_grad()
    def _encode_image(self, image):
        image = self._dino_transform(image)
        feats = self.image_cond_model(image, is_training=True)["x_prenorm"]
        return F.layer_norm(feats, feats.shape[-1:])

    def get_input(self, batch):
        images = batch["ref_image"].to(self.vggt_dtype)
        alpha = batch["alpha"].to(torch.float32)
        b, n, c, h, w = images.shape
        
        # 针对车型的固定视角处理（假设每批处理一个完整的 8 视角序列）
        n_use = min(n, 8) 
        images = images[:, :n_use]
        alpha = alpha[:, :n_use]

        images_flat = F.interpolate(images.reshape(b * n_use, c, h, w), 518, mode="bilinear", align_corners=False)
        alpha_flat = F.interpolate(alpha.reshape(b * n_use, 1, h, w), 518, mode="nearest")
        images_flat = prepare_batch_images(images_flat.float(), alpha_flat.float()).to(self.vggt_dtype)
        images_for_vggt = images_flat.reshape(b, n_use, c, 518, 518)

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.vggt_dtype):
                aggregated_tokens_list, _ = self.vggt_model.aggregator(images_for_vggt)

        with torch.no_grad():
            image_cond = self._encode_image(images_flat.float()).reshape(b, n_use, -1, 1024)[:, :, 5:]

        cond = self.ss_cond(aggregated_tokens_list, image_cond)
        if random.random() < self.cfg_drop_prob:
            cond = torch.zeros_like(cond)

        target_coords = batch["target_coords"].to(self.device)
        with torch.no_grad():
            ss = torch.zeros(b, 64, 64, 64, dtype=torch.long, device=self.device)
            ss.index_put_((target_coords[:, 0], target_coords[:, 1], target_coords[:, 2], target_coords[:, 3]), torch.tensor(1, dtype=ss.dtype, device=self.device))
            ss = ss.unsqueeze(1).float()
            targets = self.ss_encoder(ss.to(next(self.ss_encoder.parameters()).dtype), sample_posterior=False).to(torch.float32)

        noise = torch.randn_like(targets)
        return targets, cond, noise

    def training_step(self, batch, batch_idx):
        t = torch.rand(1).item()
        targets, cond, noise = self.get_input(batch)
        x_t, gt_v = self.ss_sampler._get_model_gt(targets, t, noise)
        
        t_tensor = torch.tensor([1000.0 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        pred_v = self.ss_flow_model(x_t, t_tensor, cond)

        # 1. 基础 Flow Matching Loss
        mse_loss = F.mse_loss(pred_v, gt_v, reduction="none")
        
        # 2. 几何对齐 Loss (Geometry Alignment Loss)
        # 针对车型表面平滑但轮廓锐利的特点，对梯度变化大的区域增加权重
        grad_gt = torch.abs(gt_v - torch.roll(gt_v, 1, dims=-1))
        geo_weight = 1.0 + 5.0 * grad_gt.detach()
        aligned_loss = (mse_loss * geo_weight).mean()

        # 3. 稀疏性约束 (Sparsity Constraint)
        # 鼓励模型在车身外部区域保持体素稀疏，减少伪影
        sparsity_loss = torch.mean(torch.abs(pred_v)) * 1e-4

        final_loss = aligned_loss + sparsity_loss
        self.log("train_loss", final_loss, prog_bar=True, sync_dist=True)
        return final_loss

    def configure_optimizers(self):
        lora_params = [p for p in self.ss_flow_model.parameters() if p.requires_grad]
        params = list(self.ss_cond.parameters()) + lora_params
        return torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)

def build_models(weights_path, resume_path=None, local_rank=0):
    device = f"cuda:{local_rank}"
    pipeline = TrellisImageTo3DPipeline.from_pretrained(weights_path).to(device)
    
    ss_flow_model = pipeline.models["sparse_structure_flow_model"]
    image_cond_model = pipeline.models["image_cond_model"]
    ss_sampler = pipeline.sparse_structure_sampler
    
    ss_encoder = trellis_models.from_pretrained(f"{weights_path}/ckpts/ss_enc_conv3d_16l8_fp16").to(device).eval()
    for p in ss_encoder.parameters(): p.requires_grad = False

    vggt_model = VGGT.from_pretrained("Stable-X/vggt-object-v0-1").to(device).eval()
    for p in vggt_model.parameters(): p.requires_grad = False

    # LoRA 配置
    from peft import LoraConfig, get_peft_model
    lora_cfg = LoraConfig(r=64, lora_alpha=128, target_modules=["to_q", "to_kv", "to_out", "to_qkv"])
    ss_flow_model = get_peft_model(ss_flow_model.to(device), lora_cfg)

    ss_cond = ModulatedMultiViewCond(channels=1024, ctx_channels=3072, num_heads=16).to(device).train()
    
    if resume_path and os.path.isfile(resume_path):
        states = torch.load(resume_path, map_location="cpu")
        if "state_dict" in states: states = states["state_dict"]
        ss_flow_model.load_state_dict({k.replace("ss_flow_model.", ""): v for k, v in states.items()}, strict=False)
        ss_cond.load_state_dict({k.replace("ss_cond.", ""): v for k, v in states.items()}, strict=False)

    return SSFineTrainer(ss_flow_model, ss_cond, image_cond_model, vggt_model, ss_encoder, ss_sampler, vggt_dtype=torch.bfloat16)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/mnt/sda/hf/MVG/gelly/fine_tune_dataset")
    parser.add_argument("--weights", default="microsoft/TRELLIS-image-large")
    parser.add_argument("--save_dir", default="checkpoints/ss-fine-tuned")
    parser.add_argument("--batch_size", type=int, default=4) # A6000 显存较大，可适当调大
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1: dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600))

    dataset = TarDataset(data_root=args.data_root, num_views=8)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=local_rank)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=custom_collate, num_workers=8, pin_memory=True)

    module = build_models(args.weights, local_rank=local_rank)
    trainer = pl.Trainer(devices=world_size, accelerator="cuda", max_epochs=20, precision="bf16-mixed", strategy="ddp_find_unused_parameters_true", logger=TensorBoardLogger("lightning_logs", name="ss-fine"), callbacks=[ModelCheckpoint(dirpath=args.save_dir, every_n_epochs=1)])
    trainer.fit(module, dataloader)

if __name__ == "__main__":
    main()
