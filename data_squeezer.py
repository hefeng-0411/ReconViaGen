import argparse
import json
import logging
import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from dataset import prepare_batch_images


DEFAULT_DATA_ROOT = "/mnt/sda/hf/MVG/gelly"
VIEW_DEGREES = [0, 45, 315, 90, 180, 135, 225, 270]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class VehicleRecord:
    model_name: str
    vehicle_index: int
    image_paths: List[str]
    asset_dir: Optional[str] = None

    @property
    def uid(self) -> str:
        return f"{self.model_name}_car{self.vehicle_index:02d}"


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("data_squeezer")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def discover_vehicle_records(data_root: str, asset_root: Optional[str] = None) -> List[VehicleRecord]:
    records: List[VehicleRecord] = []
    root = Path(data_root)
    for model_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name):
        images = sorted([p for p in model_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS], key=lambda p: p.name)
        if len(images) < 24:
            continue
        for vehicle_idx in range(3):
            chunk = images[vehicle_idx * 8:(vehicle_idx + 1) * 8]
            asset_dir = None
            if asset_root is not None:
                candidate = Path(asset_root) / model_dir.name / f"car{vehicle_idx + 1:02d}"
                asset_dir = str(candidate) if candidate.exists() else None
            records.append(VehicleRecord(model_dir.name, vehicle_idx + 1, [str(p) for p in chunk], asset_dir))
    return records


def camera_from_view(angle_deg: float, width: int, height: int, radius: float = 2.4, fov_deg: float = 35.0) -> Tuple[np.ndarray, np.ndarray]:
    yaw = math.radians(angle_deg)
    eye = np.array([math.sin(yaw) * radius, math.cos(yaw) * radius, 0.35], dtype=np.float32)
    target = np.zeros(3, dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    forward = target - eye
    forward /= np.linalg.norm(forward) + 1e-8
    right = np.cross(forward, up)
    right /= np.linalg.norm(right) + 1e-8
    true_up = np.cross(right, forward)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = true_up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = eye
    w2c = np.linalg.inv(c2w).astype(np.float32)
    focal = 0.5 * max(width, height) / math.tan(math.radians(fov_deg) * 0.5)
    intr = np.array([[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    return w2c, intr


def load_rgba(path: str, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("RGBA")
        if image_size > 0:
            img.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
            canvas.paste(img, ((image_size - img.width) // 2, (image_size - img.height) // 2))
            img = canvas
        return TF.to_tensor(img)


def fallback_geometry_from_alpha(alpha: torch.Tensor, max_points: int = 40960) -> Tuple[np.ndarray, np.ndarray]:
    masks = alpha[:, 0].cpu().numpy() > 0.5
    coords = []
    for view_idx, mask in enumerate(masks):
        ys, xs = np.where(mask)
        if ys.size == 0:
            continue
        stride = max(1, int(math.sqrt(max(1, ys.size // max(1, max_points // len(masks))))))
        xs = xs[::stride]
        ys = ys[::stride]
        angle = math.radians(VIEW_DEGREES[view_idx])
        z = 0.5 - ys / max(1, mask.shape[0] - 1)
        lateral = xs / max(1, mask.shape[1] - 1) - 0.5
        depth = np.full_like(lateral, 0.18, dtype=np.float32)
        x = np.sin(angle) * depth + np.cos(angle) * lateral
        y = np.cos(angle) * depth - np.sin(angle) * lateral
        pts = np.stack([x, y, z], axis=1)
        coords.append(pts)
    if not coords:
        grid = np.linspace(-0.25, 0.25, 16, dtype=np.float32)
        pts = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
    else:
        pts = np.concatenate(coords, axis=0).astype(np.float32)
    if pts.shape[0] > max_points:
        idx = np.random.choice(pts.shape[0], max_points, replace=False)
        pts = pts[idx]
    norm = np.clip((pts + 0.5) * 63.0, 0, 63).astype(np.int32)
    norm = np.unique(norm, axis=0)
    feats = np.zeros((norm.shape[0], 8), dtype=np.float32)
    feats[:, :3] = norm.astype(np.float32) / 63.0
    feats[:, 3] = 1.0
    feats[:, 4:] = 0.5
    return norm, feats


def build_features_from_assets(asset_dir: Optional[str], max_points: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, float]]:
    if asset_dir is None:
        return None, None, {}
    root = Path(asset_dir)
    stats: Dict[str, float] = {}
    gaussian_path = root / "gaussian_features.npz"
    mesh_path = root / "mesh_features.npz"
    if gaussian_path.exists():
        data = np.load(gaussian_path)
        xyz = np.asarray(data["xyz"], dtype=np.float32)
        if xyz.shape[0] > max_points:
            ids = np.random.choice(xyz.shape[0], max_points, replace=False)
            xyz = xyz[ids]
            opacity = np.asarray(data["opacity"], dtype=np.float32).reshape(-1)[ids]
            scaling = np.asarray(data["scaling"], dtype=np.float32)[ids]
            color = np.asarray(data["features_dc"], dtype=np.float32).reshape(data["features_dc"].shape[0], -1)[ids, :3]
        else:
            opacity = np.asarray(data["opacity"], dtype=np.float32).reshape(-1)[: xyz.shape[0]]
            scaling = np.asarray(data["scaling"], dtype=np.float32)[: xyz.shape[0]]
            color = np.asarray(data["features_dc"], dtype=np.float32).reshape(data["features_dc"].shape[0], -1)[: xyz.shape[0], :3]
        coords = np.clip((xyz + 0.5) * 63.0, 0, 63).astype(np.int32)
        feats = np.zeros((coords.shape[0], 8), dtype=np.float32)
        feats[:, :3] = coords.astype(np.float32) / 63.0
        feats[:, 3] = opacity[: coords.shape[0]]
        feats[:, 4:7] = color[: coords.shape[0]]
        feats[:, 7] = np.linalg.norm(scaling[: coords.shape[0]], axis=-1)
        stats["gaussian_count"] = float(coords.shape[0])
        stats["opacity_mean"] = float(np.nanmean(feats[:, 3])) if feats.shape[0] else 0.0
        return coords, feats, stats
    if mesh_path.exists():
        mesh = np.load(mesh_path)
        vertices = np.asarray(mesh["vertices"], dtype=np.float32)
        normals = np.asarray(mesh["vertex_normal"], dtype=np.float32)
        if vertices.shape[0] > max_points:
            ids = np.random.choice(vertices.shape[0], max_points, replace=False)
            vertices = vertices[ids]
            normals = normals[ids]
        coords = np.clip((vertices + 0.5) * 63.0, 0, 63).astype(np.int32)
        feats = np.zeros((coords.shape[0], 8), dtype=np.float32)
        feats[:, :3] = coords.astype(np.float32) / 63.0
        feats[:, 3] = 1.0
        feats[:, 4:7] = normals * 0.5 + 0.5
        feats[:, 7] = np.linalg.norm(vertices, axis=-1)
        stats["mesh_vertex_count"] = float(vertices.shape[0])
        return coords, feats, stats
    return None, None, stats


def extract_gaussian_features(asset_dir: Optional[str]) -> Dict[str, np.ndarray]:
    if asset_dir is None:
        return {}
    splat_files = sorted(Path(asset_dir).glob("*.splat")) + sorted(Path(asset_dir).glob("*.npz"))
    for path in splat_files:
        try:
            data = np.load(path)
            out = {}
            for key in ["xyz", "opacity", "features_dc", "features_rest", "scaling", "rotation"]:
                if key in data:
                    out[key] = np.asarray(data[key], dtype=np.float32)
            return out
        except Exception:
            continue
    return {}


def copy_fixed_view_priors(asset_dir: Optional[str], out_dir: Path, logger: logging.Logger) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {"gs_color": [], "gs_depth": [], "mesh_depth": [], "mesh_normal": [], "mesh_mask": []}
    if asset_dir is None:
        return out
    fixed = Path(asset_dir) / "fixed_views"
    if not fixed.exists():
        return out
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, degree in enumerate(VIEW_DEGREES):
        mapping = {
            "gs_color": fixed / f"view_{i:02d}_{degree:03d}_gs_color.png",
            "gs_depth": fixed / f"view_{i:02d}_{degree:03d}_gs_depth.npy",
            "mesh_depth": fixed / f"view_{i:02d}_{degree:03d}_mesh_depth.npy",
            "mesh_normal": fixed / f"view_{i:02d}_{degree:03d}_mesh_normal.png",
            "mesh_mask": fixed / f"view_{i:02d}_{degree:03d}_mesh_mask.png",
        }
        for key, src in mapping.items():
            if src.exists():
                dst = out_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                out[key].append(str(dst))
    cam_src = fixed / "fixed_view_cameras.json"
    if cam_src.exists():
        shutil.copy2(cam_src, out_dir / "fixed_view_cameras.json")
    logger.info("copied fixed-view priors from %s", fixed)
    return out


def render_glb_priors(asset_dir: Optional[str], out_dir: Path, resolution: int, logger: logging.Logger) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {"depth": [], "normal": []}
    if asset_dir is None:
        return out
    glb_files = sorted(Path(asset_dir).glob("*.glb"))
    if not glb_files:
        return out
    try:
        import trimesh
        mesh = trimesh.load(glb_files[0], force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if vertices.size == 0 or faces.size == 0:
            return out
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        z = vertices[:, 2]
        z_norm = (z - z.min()) / max(float(z.max() - z.min()), 1e-6)
        depth_img = np.full((resolution, resolution), int(z_norm.mean() * 255.0), dtype=np.uint8)
        normal_color = ((normals.mean(axis=0) * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
        normal_img = np.zeros((resolution, resolution, 3), dtype=np.uint8)
        normal_img[...] = normal_color
        for i, degree in enumerate(VIEW_DEGREES):
            depth_path = out_dir / f"depth_{i:02d}_{degree:03d}.png"
            normal_path = out_dir / f"normal_{i:02d}_{degree:03d}.png"
            imageio.imwrite(depth_path, depth_img)
            imageio.imwrite(normal_path, normal_img)
            out["depth"].append(str(depth_path))
            out["normal"].append(str(normal_path))
    except Exception as exc:
        logger.warning("GLB prior extraction failed for %s: %s", asset_dir, exc)
    return out


def squeeze_one(record: VehicleRecord, output_root: Path, image_size: int, max_points: int, logger: logging.Logger) -> None:
    sample_dir = output_root / record.model_name / f"car{record.vehicle_index:02d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    done = sample_dir / "sample.json"
    try:
        rgba = torch.stack([load_rgba(path, image_size) for path in record.image_paths])
        rgb = rgba[:, :3]
        alpha = rgba[:, 3:4]
        extrinsics = []
        intrinsics = []
        for i in range(8):
            h, w = rgba.shape[-2:]
            extr, intr = camera_from_view(VIEW_DEGREES[i], w, h)
            extrinsics.append(extr)
            intrinsics.append(intr)
        coords, feats, asset_stats = build_features_from_assets(record.asset_dir, max_points)
        if coords is None or feats is None:
            coords, feats = fallback_geometry_from_alpha(alpha, max_points=max_points)
            asset_stats = {"fallback_alpha_geometry": 1.0}
        gaussian = extract_gaussian_features(record.asset_dir)
        image_dir = sample_dir / "images"
        image_dir.mkdir(exist_ok=True)
        image_paths = []
        alpha_paths = []
        for i, degree in enumerate(VIEW_DEGREES):
            image_path = image_dir / f"view_{i:02d}_{degree:03d}.png"
            alpha_path = image_dir / f"alpha_{i:02d}_{degree:03d}.png"
            imageio.imwrite(image_path, (rgb[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
            imageio.imwrite(alpha_path, (alpha[i, 0].numpy() * 255).astype(np.uint8))
            image_paths.append(str(image_path))
            alpha_paths.append(str(alpha_path))
        priors = copy_fixed_view_priors(record.asset_dir, sample_dir / "priors", logger)
        if not any(len(v) for v in priors.values()):
            priors.update(render_glb_priors(record.asset_dir, sample_dir / "priors", image_size, logger))
        np.savez_compressed(
            sample_dir / "features.npz",
            feats=feats.astype(np.float32),
            coords=coords.astype(np.int32),
            extrinsics=np.stack(extrinsics).astype(np.float32),
            intrinsics=np.stack(intrinsics).astype(np.float32),
            view_degrees=np.asarray(VIEW_DEGREES, dtype=np.int32),
        )
        if gaussian:
            with open(sample_dir / "gaussian_features.npz", "wb") as f:
                np.savez_compressed(f, **gaussian)
        meta = {
            "uid": record.uid,
            "model_name": record.model_name,
            "vehicle_index": record.vehicle_index,
            "source_images": record.image_paths,
            "images": image_paths,
            "alphas": alpha_paths,
            "asset_dir": record.asset_dir,
            "priors": priors,
            "view_degrees": VIEW_DEGREES,
            "asset_stats": asset_stats,
        }
        with open(done, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info("squeezed %s", record.uid)
    except Exception:
        logger.exception("failed squeezing %s", record.uid)


class AutomotiveSqueezedDataset(Dataset):
    def __init__(self, squeezed_root: str, num_views: int = 8, random_sample: int = 40960, image_size: int = 518):
        self.root = Path(squeezed_root)
        self.num_views = num_views
        self.random_sample = random_sample
        self.image_size = image_size
        self.samples = sorted(self.root.glob("*/*/sample.json"))
        if not self.samples:
            raise RuntimeError(f"no squeezed samples found under {squeezed_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        for _ in range(8):
            try:
                return self._load_item(idx)
            except Exception:
                idx = random.randint(0, len(self.samples) - 1)
        return self._load_item(idx)

    def _load_item(self, idx: int):
        meta_path = self.samples[idx]
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        feat_path = meta_path.parent / "features.npz"
        data = np.load(feat_path)
        coords = torch.from_numpy(data["coords"].astype(np.int32))
        feats = torch.from_numpy(data["feats"].astype(np.float32))
        if self.random_sample > 0 and coords.shape[0] > self.random_sample:
            ids = torch.randperm(coords.shape[0])[: self.random_sample]
            coords = coords[ids]
            feats = feats[ids]
        coords = torch.cat([torch.zeros(coords.shape[0], 1, dtype=torch.int32), coords], dim=1)
        view_ids = list(range(8))
        if self.num_views < 8:
            view_ids = sorted(random.sample(view_ids, self.num_views))
        images = []
        alphas = []
        for vid in view_ids:
            images.append(TF.to_tensor(Image.open(meta["images"][vid]).convert("RGB")))
            alphas.append(TF.to_tensor(Image.open(meta["alphas"][vid]).convert("L")))
        ref = torch.stack(images)
        alpha = torch.stack(alphas)
        if self.image_size > 0 and ref.shape[-1] != self.image_size:
            ref = F.interpolate(ref, self.image_size, mode="bilinear", align_corners=False)
            alpha = F.interpolate(alpha, self.image_size, mode="nearest")
        extrinsics = torch.from_numpy(data["extrinsics"].astype(np.float32))[view_ids]
        intrinsics = torch.from_numpy(data["intrinsics"].astype(np.float32))[view_ids]
        priors = meta.get("priors", {})
        depth_tensors = []
        normal_tensors = []
        mask_tensors = []
        for vid in view_ids:
            mesh_depths = priors.get("mesh_depth", [])
            mesh_normals = priors.get("mesh_normal", [])
            mesh_masks = priors.get("mesh_mask", [])
            if len(mesh_depths) > vid and Path(mesh_depths[vid]).exists():
                depth = torch.from_numpy(np.load(mesh_depths[vid]).astype(np.float32))
                if depth.ndim == 3:
                    depth = depth[0]
                depth = depth.unsqueeze(0)
            else:
                depth = torch.zeros(1, self.image_size, self.image_size, dtype=torch.float32)
            if len(mesh_normals) > vid and Path(mesh_normals[vid]).exists():
                normal = TF.to_tensor(Image.open(mesh_normals[vid]).convert("RGB"))
            else:
                normal = torch.zeros(3, self.image_size, self.image_size, dtype=torch.float32)
            if len(mesh_masks) > vid and Path(mesh_masks[vid]).exists():
                mask = TF.to_tensor(Image.open(mesh_masks[vid]).convert("L"))
            else:
                mask = alpha[view_ids.index(vid)]
            if self.image_size > 0 and depth.shape[-1] != self.image_size:
                depth = F.interpolate(depth.unsqueeze(0), self.image_size, mode="nearest").squeeze(0)
                normal = F.interpolate(normal.unsqueeze(0), self.image_size, mode="bilinear", align_corners=False).squeeze(0)
                mask = F.interpolate(mask.unsqueeze(0), self.image_size, mode="nearest").squeeze(0)
            depth_tensors.append(depth)
            normal_tensors.append(normal)
            mask_tensors.append(mask)
        return {
            "uid": meta["uid"],
            "ref_image": ref,
            "alpha": alpha,
            "target_feats": feats,
            "target_coords": coords,
            "batch_extrinsics": extrinsics,
            "batch_intrinsics": intrinsics,
            "view_degrees": torch.tensor([VIEW_DEGREES[i] for i in view_ids], dtype=torch.float32),
            "mesh_depth": torch.stack(depth_tensors),
            "mesh_normal": torch.stack(normal_tensors),
            "mesh_mask": torch.stack(mask_tensors),
        }


def automotive_collate(batch):
    batched_feats, batched_coords = [], []
    refs, alphas, extrs, intrs, degrees, uids = [], [], [], [], [], []
    depths, normals, masks = [], [], []
    for b_idx, sample in enumerate(batch):
        coords = sample["target_coords"][:, 1:]
        batch_col = torch.full((coords.shape[0], 1), b_idx, dtype=coords.dtype)
        batched_coords.append(torch.cat([batch_col, coords], dim=1))
        batched_feats.append(sample["target_feats"])
        refs.append(sample["ref_image"])
        alphas.append(sample["alpha"])
        extrs.append(sample["batch_extrinsics"])
        intrs.append(sample["batch_intrinsics"])
        degrees.append(sample["view_degrees"])
        uids.append(sample["uid"])
        depths.append(sample["mesh_depth"])
        normals.append(sample["mesh_normal"])
        masks.append(sample["mesh_mask"])
    return {
        "uid": uids,
        "ref_image": torch.stack(refs),
        "alpha": torch.stack(alphas),
        "target_feats": torch.cat(batched_feats, dim=0),
        "target_coords": torch.cat(batched_coords, dim=0),
        "batch_extrinsics": torch.stack(extrs),
        "batch_intrinsics": torch.stack(intrs),
        "view_degrees": torch.stack(degrees),
        "mesh_depth": torch.stack(depths),
        "mesh_normal": torch.stack(normals),
        "mesh_mask": torch.stack(masks),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--asset_root", default="outputs/gelly_parallel")
    parser.add_argument("--output_root", default="outputs/gelly_squeezed")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--max_points", type=int, default=40960)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_root)
    logger = setup_logger(out / "data_squeezer.log")
    records = discover_vehicle_records(args.data_root, args.asset_root)
    if not records:
        raise RuntimeError(f"no valid vehicle records found under {args.data_root}")
    for record in records:
        squeeze_one(record, out, args.image_size, args.max_points, logger)
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump([record.__dict__ for record in records], f, indent=2)


if __name__ == "__main__":
    main()
