import argparse
import datetime
import os
import sys

os.environ.setdefault("SPCONV_ALGO", "native")

import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, DistributedSampler

from data_squeezer import AutomotiveSqueezedDataset, automotive_collate
from train_ss import SSTrainer, build_models


class AutomotiveSSTrainer(SSTrainer):
    def __init__(
        self,
        *args,
        mv_loss_weight: float = 0.05,
        geo_loss_weight: float = 0.1,
        silhouette_loss_weight: float = 0.05,
        symmetry_loss_weight: float = 0.03,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.mv_loss_weight = mv_loss_weight
        self.geo_loss_weight = geo_loss_weight
        self.silhouette_loss_weight = silhouette_loss_weight
        self.symmetry_loss_weight = symmetry_loss_weight

    def _multiview_consistency_loss(self, batch) -> torch.Tensor:
        images = batch["ref_image"].to(self.device).float()
        alpha = batch["alpha"].to(self.device).float()
        masked = images * alpha
        per_view_rgb = masked.flatten(3).sum(dim=-1) / alpha.flatten(3).sum(dim=-1).clamp_min(1.0)
        center = per_view_rgb.mean(dim=1, keepdim=True)
        return F.smooth_l1_loss(per_view_rgb, center.expand_as(per_view_rgb))

    def _geometric_alignment_loss(self, pred_v: torch.Tensor, gt_v: torch.Tensor, batch) -> torch.Tensor:
        coords = batch["target_coords"].to(self.device).float()
        if coords.numel() == 0:
            return pred_v.new_zeros(())
        xyz = coords[:, 1:] / 63.0 - 0.5
        radius = torch.linalg.norm(xyz, dim=-1)
        compactness = torch.relu(radius - 0.75).mean()
        z_floor = torch.relu(-0.48 - xyz[:, 2]).mean()
        height_prior = torch.relu(xyz[:, 2] - 0.55).mean()
        velocity_alignment = F.smooth_l1_loss(pred_v.float(), gt_v.float())
        return 0.25 * compactness + 0.15 * (z_floor + height_prior) + velocity_alignment

    def _silhouette_prior_loss(self, batch) -> torch.Tensor:
        alpha = batch["alpha"].to(self.device).float()
        mesh_mask = batch.get("mesh_mask")
        if mesh_mask is None:
            return alpha.new_zeros(())
        mesh_mask = mesh_mask.to(self.device).float()
        if mesh_mask.shape[-2:] != alpha.shape[-2:]:
            mesh_mask = F.interpolate(
                mesh_mask.flatten(0, 1),
                alpha.shape[-2:],
                mode="nearest",
            ).reshape_as(alpha)
        alpha_area = alpha.flatten(2).mean(dim=-1)
        mesh_area = mesh_mask.flatten(2).mean(dim=-1)
        area_loss = F.smooth_l1_loss(mesh_area, alpha_area)
        edge_alpha_x = torch.abs(alpha[..., :, 1:] - alpha[..., :, :-1]).mean()
        edge_mesh_x = torch.abs(mesh_mask[..., :, 1:] - mesh_mask[..., :, :-1]).mean()
        edge_alpha_y = torch.abs(alpha[..., 1:, :] - alpha[..., :-1, :]).mean()
        edge_mesh_y = torch.abs(mesh_mask[..., 1:, :] - mesh_mask[..., :-1, :]).mean()
        return area_loss + F.smooth_l1_loss(edge_mesh_x + edge_mesh_y, edge_alpha_x + edge_alpha_y)

    def _bilateral_vehicle_symmetry_loss(self, batch) -> torch.Tensor:
        coords = batch["target_coords"].to(self.device).float()
        feats = batch["target_feats"].to(self.device).float()
        if coords.shape[0] < 16:
            return feats.new_zeros(())
        xyz = coords[:, 1:] / 63.0 - 0.5
        left = feats[xyz[:, 0] < -0.02]
        right = feats[xyz[:, 0] > 0.02]
        if left.numel() == 0 or right.numel() == 0:
            return feats.new_zeros(())
        left_mean = left.mean(dim=0)
        right_mean = right.mean(dim=0)
        return F.smooth_l1_loss(left_mean, right_mean)

    def training_step(self, batch, batch_idx):
        t = torch.rand(1).item()
        targets, cond, noise = self.get_input(batch)
        x_t, gt_v = self.ss_sampler._get_model_gt(targets, t, noise)
        t_tensor = torch.tensor([1000.0 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        pred_v = self.ss_flow_model(x_t, t_tensor, cond)
        fm = F.mse_loss(pred_v, gt_v, reduction="none")
        fm = fm[~torch.isnan(fm)].mean()
        mv = self._multiview_consistency_loss(batch)
        geo = self._geometric_alignment_loss(pred_v, gt_v, batch)
        silhouette = self._silhouette_prior_loss(batch)
        symmetry = self._bilateral_vehicle_symmetry_loss(batch)
        loss = (
            fm
            + self.mv_loss_weight * mv
            + self.geo_loss_weight * geo
            + self.silhouette_loss_weight * silhouette
            + self.symmetry_loss_weight * symmetry
        )
        self.log_dict(
            {
                "train_loss": loss,
                "flow_loss": fm,
                "mv_consistency_loss": mv,
                "geo_alignment_loss": geo,
                "silhouette_prior_loss": silhouette,
                "symmetry_prior_loss": symmetry,
            },
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            list(self.ss_cond.parameters()) + [p for p in self.ss_flow_model.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2000, T_mult=2, eta_min=self.lr * 0.05)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="outputs/gelly_squeezed")
    parser.add_argument("--weights", default="microsoft/TRELLIS-image-large")
    parser.add_argument("--save_dir", default="checkpoints/ss-gelly-fine")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--num_views", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--accum_batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--random_sample", type=int, default=40960)
    parser.add_argument("--precision", choices=["16-mixed", "bf16-mixed"], default="bf16-mixed")
    parser.add_argument("--gradient_clip_val", type=float, default=0.5)
    parser.add_argument("--mv_loss_weight", type=float, default=0.05)
    parser.add_argument("--geo_loss_weight", type=float, default=0.1)
    parser.add_argument("--silhouette_loss_weight", type=float, default=0.05)
    parser.add_argument("--symmetry_loss_weight", type=float, default=0.03)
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
    module.__class__ = AutomotiveSSTrainer
    module.mv_loss_weight = args.mv_loss_weight
    module.geo_loss_weight = args.geo_loss_weight
    module.silhouette_loss_weight = args.silhouette_loss_weight
    module.symmetry_loss_weight = args.symmetry_loss_weight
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
