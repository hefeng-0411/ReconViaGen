"""
SLAT (Structured Latent) 模型顶尖水平高精度微调脚本。
针对车型表面纹理与高频细节优化，融入细节感知 Loss。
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
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheels", "vggt"))

from dataset import TarDataset, custom_collate, prepare_batch_images
from trellis.pipelines.trellis_image_to_3d import TrellisImageTo3DPipeline
from trellis.models.structured_latent_flow import ModulatedSLATMultiViewCond
import trellis.modules.sparse as sp
from torchvision import transforms
from wheels.vggt.vggt.models.vggt import VGGT

class SLATFineTrainer(pl.LightningModule):
    def __init__(self, slat_flow_model, slat_cond, image_cond_model, vggt_model, slat_sampler, slat_normalization, lr=1e-4, cfg_drop_prob=0.1, vggt_dtype=torch.bfloat16):
        super().__init__()
        self.slat_flow_model = slat_flow_model
        self.slat_cond = slat_cond
        self.image_cond_model = image_cond_model
        self.vggt_model = vggt_model
        self.slat_sampler = slat_sampler
        self.slat_normalization = slat_normalization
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
        flow_dtype = next(self.slat_flow_model.parameters()).dtype
        std = torch.tensor(self.slat_normalization["std"], device=self.device)[None].to(flow_dtype)
        mean = torch.tensor(self.slat_normalization["mean"], device=self.device)[None].to(flow_dtype)

        images = batch["ref_image"].to(self.vggt_dtype)
        alpha = batch["alpha"].to(torch.float32)
        b, n, c, h, w = images.shape
        
        # 车型固定 8 视角处理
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
            image_cond = self._encode_image(images_flat.float()).reshape(b, n_use, -1, 1024).to(flow_dtype)

        cond = self.slat_cond(aggregated_tokens_list, image_cond).reshape(b, n_use, -1, 1024)
        cond = [c.squeeze(1) for c in cond.split(1, dim=1)]
        if random.random() < self.cfg_drop_prob:
            cond = [torch.zeros_like(c) for c in cond]

        target_feats = batch["target_feats"].to(flow_dtype)
        target_coords = batch["target_coords"]
        targets = sp.SparseTensor(target_feats, target_coords).to(self.device)
        targets = (targets - mean) / std
        noise = sp.SparseTensor(feats=torch.randn_like(target_feats).to(self.device), coords=target_coords.to(self.device))
        
        return targets, cond, noise, b

    def training_step(self, batch, batch_idx):
        t = torch.rand(1).item()
        targets, cond, noise, batch_size = self.get_input(batch)
        x_t, gt_v = self.slat_sampler._get_model_gt(targets, t, noise)
        
        t_tensor = torch.tensor([1000.0 * t] * batch_size, device=self.device, dtype=torch.float32)
        pred_v = self.slat_flow_model(x_t, t_tensor, cond)

        diff = pred_v.feats - gt_v.feats
        base_loss = (diff ** 2)
        
        # 1. 细节感知 Loss (Detail-aware Loss)
        # 针对车身反光、腰线等高频特征，计算局部方差作为权重
        detail_weight = torch.std(gt_v.feats, dim=-1, keepdim=True) + 1e-5
        weighted_loss = (base_loss * detail_weight)
        
        # 2. 球谐系数一致性约束 (SH Consistency)
        # 强化对颜色直流分量（features_dc）的拟合精度，确保车身颜色准确
        sh_dc_loss = F.mse_loss(pred_v.feats[:, :3], gt_v.feats[:, :3]) * 2.0
        
        valid = ~torch.isnan(weighted_loss)
        final_loss = weighted_loss[valid].mean() + sh_dc_loss

        self.log("train_loss", final_loss, prog_bar=True, sync_dist=True)
        return final_loss

    def configure_optimizers(self):
        lora_params = [p for p in self.slat_flow_model.parameters() if p.requires_grad]
        params = list(self.slat_cond.parameters()) + lora_params
        return torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)

def build_models(weights_path, resume_path=None, local_rank=0):
    device = f"cuda:{local_rank}"
    pipeline = TrellisImageTo3DPipeline.from_pretrained(weights_path).to(device)
    
    slat_flow_model = pipeline.models["slat_flow_model"]
    image_cond_model = pipeline.models["image_cond_model"]
    slat_sampler = pipeline.slat_sampler
    slat_normalization = pipeline.slat_normalization

    vggt_model = VGGT.from_pretrained("Stable-X/vggt-object-v0-1").to(device).eval()
    for p in vggt_model.parameters(): p.requires_grad = False

    from peft import LoraConfig, get_peft_model
    lora_cfg = LoraConfig(r=128, lora_alpha=256, target_modules=["to_q", "to_kv", "to_out", "to_qkv"])
    slat_flow_model = get_peft_model(slat_flow_model.to(device), lora_cfg)

    slat_cond = ModulatedSLATMultiViewCond(channels=1024, ctx_channels=3072).to(device).train()
    
    if resume_path and os.path.isfile(resume_path):
        states = torch.load(resume_path, map_location="cpu")
        if "state_dict" in states: states = states["state_dict"]
        slat_flow_model.load_state_dict({k.replace("slat_flow_model.", ""): v for k, v in states.items()}, strict=False)
        slat_cond.load_state_dict({k.replace("slat_cond.", ""): v for k, v in states.items()}, strict=False)

    return SLATFineTrainer(slat_flow_model, slat_cond, image_cond_model, vggt_model, slat_sampler, slat_normalization, vggt_dtype=torch.bfloat16)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/mnt/sda/hf/MVG/gelly/fine_tune_dataset")
    parser.add_argument("--weights", default="microsoft/TRELLIS-image-large")
    parser.add_argument("--save_dir", default="checkpoints/slat-fine-tuned")
    parser.add_argument("--batch_size", type=int, default=2) # SLAT 显存占用较大
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1: dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600))

    dataset = TarDataset(data_root=args.data_root, num_views=8, random_sample=40960)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=local_rank)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=custom_collate, num_workers=8, pin_memory=True)

    module = build_models(args.weights, local_rank=local_rank)
    trainer = pl.Trainer(devices=world_size, accelerator="cuda", max_epochs=20, precision="bf16-mixed", strategy="ddp_find_unused_parameters_true", logger=TensorBoardLogger("lightning_logs", name="slat-fine"), callbacks=[ModelCheckpoint(dirpath=args.save_dir, every_n_epochs=1)])
    trainer.fit(module, dataloader)

if __name__ == "__main__":
    main()
