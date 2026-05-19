import argparse
import datetime
import os

os.environ.setdefault("SPCONV_ALGO", "native")

import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, DistributedSampler

from data_squeezer import AutomotiveSqueezedDataset, automotive_collate
from train_slat import SLATTrainer, build_models


class AutomotiveSLATTrainer(SLATTrainer):
    def __init__(
        self,
        *args,
        surface_loss_weight: float = 0.05,
        detail_loss_weight: float = 0.08,
        opacity_loss_weight: float = 0.02,
        normal_loss_weight: float = 0.04,
        depth_loss_weight: float = 0.03,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.surface_loss_weight = surface_loss_weight
        self.detail_loss_weight = detail_loss_weight
        self.opacity_loss_weight = opacity_loss_weight
        self.normal_loss_weight = normal_loss_weight
        self.depth_loss_weight = depth_loss_weight

    def _surface_smoothing_loss(self, feats: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        if feats.shape[0] < 2:
            return feats.new_zeros(())
        xyz = coords[:, 1:].float()
        order = torch.argsort(coords[:, 0] * 262144 + coords[:, 1] * 4096 + coords[:, 2] * 64 + coords[:, 3])
        f = feats[order]
        x = xyz[order]
        close = (torch.linalg.norm(x[1:] - x[:-1], dim=-1) <= 2.0).float().unsqueeze(-1)
        if close.sum() < 1:
            return feats.new_zeros(())
        return (torch.abs(f[1:] - f[:-1]) * close).sum() / close.sum().clamp_min(1.0)

    def _detail_aware_perceptual_loss(self, pred: torch.Tensor, target: torch.Tensor, batch) -> torch.Tensor:
        images = batch["ref_image"].to(self.device).float()
        gx = torch.abs(images[..., :, 1:] - images[..., :, :-1]).mean()
        gy = torch.abs(images[..., 1:, :] - images[..., :-1, :]).mean()
        normals = batch.get("mesh_normal")
        if normals is not None:
            normals = normals.to(self.device).float()
            ngx = torch.abs(normals[..., :, 1:] - normals[..., :, :-1]).mean()
            ngy = torch.abs(normals[..., 1:, :] - normals[..., :-1, :]).mean()
            detail_weight = (1.0 + 6.0 * (gx + gy) + 4.0 * (ngx + ngy)).detach()
        else:
            detail_weight = (1.0 + 8.0 * (gx + gy)).detach()
        return detail_weight * F.smooth_l1_loss(pred.float(), target.float())

    def _opacity_prior_loss(self, batch) -> torch.Tensor:
        feats = batch["target_feats"].to(self.device).float()
        if feats.shape[-1] < 4:
            return feats.new_zeros(())
        opacity = feats[:, 3].clamp(0, 1)
        return torch.mean(opacity * (1.0 - opacity))

    def _normal_alignment_loss(self, batch) -> torch.Tensor:
        feats = batch["target_feats"].to(self.device).float()
        normals = batch.get("mesh_normal")
        if feats.shape[-1] < 7 or normals is None:
            return feats.new_zeros(())
        sparse_normal_proxy = F.normalize(feats[:, 4:7] * 2.0 - 1.0, dim=-1).mean(dim=0)
        dense_normal = normals.to(self.device).float() * 2.0 - 1.0
        mask = batch.get("mesh_mask")
        if mask is not None:
            mask = mask.to(self.device).float()
            dense_normal_proxy = (dense_normal * mask).flatten(0, 1).flatten(1).sum(dim=1)
            denom = mask.flatten(0, 1).flatten(1).sum(dim=1).clamp_min(1.0)
            dense_normal_proxy = (dense_normal_proxy / denom).mean().view(1)
        else:
            dense_normal_proxy = dense_normal.mean(dim=(0, 1, 3, 4))
        dense_scalar = dense_normal_proxy.mean()
        sparse_scalar = sparse_normal_proxy.mean()
        return F.smooth_l1_loss(sparse_scalar, dense_scalar)

    def _depth_compactness_loss(self, batch) -> torch.Tensor:
        depth = batch.get("mesh_depth")
        feats = batch["target_feats"].to(self.device).float()
        if depth is None:
            return feats.new_zeros(())
        depth = depth.to(self.device).float()
        valid = depth > 0
        if valid.sum() < 1:
            return feats.new_zeros(())
        d = depth[valid]
        depth_tv = torch.abs(depth[..., :, 1:] - depth[..., :, :-1]).mean() + torch.abs(depth[..., 1:, :] - depth[..., :-1, :]).mean()
        return d.std() * 0.1 + depth_tv

    def training_step(self, batch, batch_idx):
        t = torch.rand(1).item()
        targets, cond, noise, batch_size = self.get_input(batch)
        x_t, gt_v = self.slat_sampler._get_model_gt(targets, t, noise)
        t_tensor = torch.tensor([1000.0 * t] * batch_size, device=self.device, dtype=torch.float32)
        pred_v = self.slat_flow_model(x_t, t_tensor, cond)
        diff = pred_v.feats - gt_v.feats
        valid = ~torch.isnan(diff)
        flow_loss = (diff[valid] ** 2).mean()
        smooth = self._surface_smoothing_loss(pred_v.feats, pred_v.coords)
        detail = self._detail_aware_perceptual_loss(pred_v.feats, gt_v.feats, batch)
        opacity = self._opacity_prior_loss(batch)
        normal = self._normal_alignment_loss(batch)
        depth = self._depth_compactness_loss(batch)
        loss = (
            flow_loss
            + self.surface_loss_weight * smooth
            + self.detail_loss_weight * detail
            + self.opacity_loss_weight * opacity
            + self.normal_loss_weight * normal
            + self.depth_loss_weight * depth
        )
        self.log_dict(
            {
                "train_loss": loss,
                "flow_loss": flow_loss,
                "surface_smoothing_loss": smooth,
                "detail_perceptual_loss": detail,
                "opacity_prior_loss": opacity,
                "normal_alignment_loss": normal,
                "depth_compactness_loss": depth,
            },
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            list(self.slat_cond.parameters()) + [p for p in self.slat_flow_model.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=max(1, self.trainer.estimated_stepping_batches),
            pct_start=0.05,
            div_factor=10.0,
            final_div_factor=20.0,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="outputs/gelly_squeezed")
    parser.add_argument("--weights", default="microsoft/TRELLIS-image-large")
    parser.add_argument("--save_dir", default="checkpoints/slat-gelly-fine")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--num_views", type=int, default=8)
    parser.add_argument("--random_sample", type=int, default=40960)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--accum_batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--precision", choices=["16-mixed", "bf16-mixed"], default="bf16-mixed")
    parser.add_argument("--gradient_clip_val", type=float, default=0.5)
    parser.add_argument("--surface_loss_weight", type=float, default=0.05)
    parser.add_argument("--detail_loss_weight", type=float, default=0.08)
    parser.add_argument("--opacity_loss_weight", type=float, default=0.02)
    parser.add_argument("--normal_loss_weight", type=float, default=0.04)
    parser.add_argument("--depth_loss_weight", type=float, default=0.03)
    return parser.parse_args()


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600))
    dataset = AutomotiveSqueezedDataset(args.data_root, num_views=args.num_views, random_sample=args.random_sample)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=world_rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=automotive_collate,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    module = build_models(args.weights, args.resume, local_rank)
    module.lr = args.lr
    module.__class__ = AutomotiveSLATTrainer
    module.surface_loss_weight = args.surface_loss_weight
    module.detail_loss_weight = args.detail_loss_weight
    module.opacity_loss_weight = args.opacity_loss_weight
    module.normal_loss_weight = args.normal_loss_weight
    module.depth_loss_weight = args.depth_loss_weight
    os.makedirs(args.save_dir, exist_ok=True)
    trainer = pl.Trainer(
        devices=world_size,
        accelerator="cuda",
        max_epochs=args.max_epochs,
        precision=args.precision,
        strategy="ddp_find_unused_parameters_true",
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        logger=TensorBoardLogger("lightning_logs", name=os.path.basename(args.save_dir), version=""),
        callbacks=[
            ModelCheckpoint(dirpath=args.save_dir, every_n_train_steps=500, every_n_epochs=1, save_top_k=-1, save_weights_only=True),
            LearningRateMonitor(logging_interval="step"),
        ],
        accumulate_grad_batches=args.accum_batches,
        gradient_clip_val=args.gradient_clip_val,
    )
    trainer.fit(module, dataloader)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
