import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

os.environ.setdefault("SPCONV_ALGO", "native")

import imageio
import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image

from trellis.pipelines import TrellisVGGTTo3DPipeline
from trellis.utils import postprocessing_utils, render_utils


VIEW_DEGREES = [0, 45, 315, 90, 180, 135, 225, 270]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DATA_ROOT = "/mnt/sda/hf/MVG/gelly"


@dataclass(frozen=True)
class VehicleJob:
    model_name: str
    vehicle_index: int
    image_paths: List[str]

    @property
    def vehicle_name(self) -> str:
        return f"{self.model_name}_car{self.vehicle_index:02d}"


def setup_logger(log_dir: Path, rank: int) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"batch_infer_rank{rank}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | rank=%(rank)s | %(message)s")
    file_handler = logging.FileHandler(log_dir / f"rank{rank}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger = logging.LoggerAdapter(logger, {"rank": rank})
    return logger


def list_vehicle_jobs(data_root: Path) -> List[VehicleJob]:
    jobs: List[VehicleJob] = []
    if not data_root.exists():
        raise FileNotFoundError(f"dataset root does not exist: {data_root}")
    for model_dir in sorted([p for p in data_root.iterdir() if p.is_dir()], key=lambda p: p.name):
        images = sorted([p for p in model_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS], key=lambda p: p.name)
        if len(images) < 24:
            continue
        for vehicle_idx in range(3):
            chunk = images[vehicle_idx * 8:(vehicle_idx + 1) * 8]
            if len(chunk) == 8:
                jobs.append(VehicleJob(model_dir.name, vehicle_idx + 1, [str(p) for p in chunk]))
    return jobs


def load_vehicle_images(paths: Sequence[str], resolution: int) -> List[Image.Image]:
    images: List[Image.Image] = []
    for path in paths:
        with Image.open(path) as img:
            img = img.convert("RGBA")
            w, h = img.size
            if max(w, h) != resolution:
                scale = resolution / float(max(w, h))
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            images.append(img.copy())
    return images


def save_gaussian_splat_npz(gs, path: Path) -> None:
    arrays: Dict[str, np.ndarray] = {
        "xyz": gs.get_xyz.detach().cpu().numpy().astype(np.float32),
        "opacity": gs.get_opacity.detach().cpu().numpy().astype(np.float32),
        "features_dc": gs._features_dc.detach().cpu().numpy().astype(np.float32),
        "scaling": gs.get_scaling.detach().cpu().numpy().astype(np.float32),
        "rotation": gs.get_rotation.detach().cpu().numpy().astype(np.float32),
    }
    if getattr(gs, "_features_rest", None) is not None:
        arrays["features_rest"] = gs._features_rest.detach().cpu().numpy().astype(np.float32)
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def save_training_tensors(gs, mesh, coords: torch.Tensor, ss_noise: torch.Tensor, out_dir: Path) -> None:
    mesh_arrays = {
        "vertices": mesh.vertices.detach().cpu().numpy().astype(np.float32),
        "faces": mesh.faces.detach().cpu().numpy().astype(np.int64),
        "vertex_normal": mesh.vertex_normal.detach().cpu().numpy().astype(np.float32),
        "face_normal": mesh.face_normal.detach().cpu().numpy().astype(np.float32),
    }
    if getattr(mesh, "vertex_attrs", None) is not None:
        mesh_arrays["vertex_attrs"] = mesh.vertex_attrs.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(out_dir / "mesh_features.npz", **mesh_arrays)
    gaussian_arrays = {
        "xyz": gs.get_xyz.detach().cpu().numpy().astype(np.float32),
        "opacity": gs.get_opacity.detach().cpu().numpy().astype(np.float32),
        "features_dc": gs._features_dc.detach().cpu().numpy().astype(np.float32),
        "scaling": gs.get_scaling.detach().cpu().numpy().astype(np.float32),
        "rotation": gs.get_rotation.detach().cpu().numpy().astype(np.float32),
    }
    if getattr(gs, "_features_rest", None) is not None:
        gaussian_arrays["features_rest"] = gs._features_rest.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(out_dir / "gaussian_features.npz", **gaussian_arrays)
    latent_arrays = {}
    if coords is not None:
        latent_arrays["ss_coords"] = coords.detach().cpu().numpy().astype(np.int32)
    if ss_noise is not None:
        latent_arrays["ss_noise"] = ss_noise.detach().cpu().numpy().astype(np.float16)
    if latent_arrays:
        np.savez_compressed(out_dir / "trellis_latents.npz", **latent_arrays)


def fixed_vehicle_cameras(device: torch.device, resolution: int, radius: float, fov: float):
    yaws = [float(np.deg2rad(d)) for d in VIEW_DEGREES]
    pitchs = [0.0] * len(yaws)
    extrinsics, intrinsics = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
        yaws,
        pitchs,
        radius,
        fov,
        device=device,
    )
    return torch.stack(extrinsics, dim=0), torch.stack(intrinsics, dim=0)


def render_fixed_view_supervision(outputs: Dict, out_dir: Path, resolution: int, logger: logging.Logger) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = outputs["gaussian"][0].get_xyz.device
    extrinsics, intrinsics = fixed_vehicle_cameras(device, resolution, radius=2.2, fov=35.0)
    intrinsics_for_render = intrinsics.clone()
    gs_render = render_utils.render_frames(
        outputs["gaussian"][0],
        extrinsics,
        intrinsics_for_render,
        {"resolution": resolution, "bg_color": (0, 0, 0), "ssaa": 1},
        need_depth=True,
        verbose=False,
    )
    mesh_render = render_utils.render_frames(
        outputs["mesh"][0],
        extrinsics,
        intrinsics_for_render,
        {"resolution": resolution, "bg_color": (0, 0, 0), "ssaa": 2},
        return_types=["normal", "depth", "mask"],
        verbose=False,
    )
    camera_meta = []
    for i, degree in enumerate(VIEW_DEGREES):
        imageio.imwrite(out_dir / f"view_{i:02d}_{degree:03d}_gs_color.png", gs_render["color"][i])
        if gs_render["depth"][i] is not None:
            np.save(out_dir / f"view_{i:02d}_{degree:03d}_gs_depth.npy", gs_render["depth"][i].astype(np.float32))
        imageio.imwrite(out_dir / f"view_{i:02d}_{degree:03d}_mesh_normal.png", mesh_render["normal"][i])
        np.save(out_dir / f"view_{i:02d}_{degree:03d}_mesh_depth.npy", mesh_render["depth"][i].astype(np.float32))
        imageio.imwrite(out_dir / f"view_{i:02d}_{degree:03d}_mesh_mask.png", (mesh_render["mask"][i] * 255).astype(np.uint8))
        camera_meta.append(
            {
                "degree": degree,
                "extrinsic": extrinsics[i].detach().cpu().numpy().tolist(),
                "intrinsic": intrinsics[i].detach().cpu().numpy().tolist(),
            }
        )
    with open(out_dir / "fixed_view_cameras.json", "w", encoding="utf-8") as f:
        json.dump(camera_meta, f, indent=2)
    logger.info("saved fixed-view supervision to %s", out_dir)


def render_trajectory(outputs: Dict, out_dir: Path, num_frames: int, resolution: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gs_video = render_utils.render_video(
        outputs["gaussian"][0],
        resolution=resolution,
        num_frames=num_frames,
        pitch=0.15,
        inverse_direction=True,
    )
    mesh_video = render_utils.render_video(
        outputs["mesh"][0],
        resolution=resolution,
        num_frames=num_frames,
        pitch=0.15,
        inverse_direction=True,
    )
    for i, frame in enumerate(gs_video["color"]):
        imageio.imwrite(out_dir / f"{i:04d}_color.png", frame)
    for i, frame in enumerate(mesh_video["normal"]):
        imageio.imwrite(out_dir / f"{i:04d}_normal.png", frame)
    camera_meta = []
    for extr, intr in zip(gs_video["extrinsics"], gs_video["intrinsics"]):
        camera_meta.append(
            {
                "extrinsic": extr.detach().cpu().numpy().tolist(),
                "intrinsic": intr.detach().cpu().numpy().tolist(),
            }
        )
    with open(out_dir / "cameras.json", "w", encoding="utf-8") as f:
        json.dump(camera_meta, f, indent=2)
    preview = [np.concatenate([gs_video["color"][i], mesh_video["normal"][i]], axis=1) for i in range(len(gs_video["color"]))]
    imageio.mimsave(out_dir / "preview_color_normal.mp4", preview, fps=15)


@torch.inference_mode()
def process_job(pipeline, job: VehicleJob, output_root: Path, args, logger: logging.Logger) -> None:
    vehicle_dir = output_root / job.model_name / f"car{job.vehicle_index:02d}"
    done_flag = vehicle_dir / "_SUCCESS.json"
    if done_flag.exists() and not args.overwrite:
        logger.info("skip existing %s", job.vehicle_name)
        return
    vehicle_dir.mkdir(parents=True, exist_ok=True)
    try:
        images = load_vehicle_images(job.image_paths, args.input_resolution)
        if args.preprocess:
            images = [pipeline.preprocess_image(img, resolution=518) for img in images]
        outputs, coords, ss_noise = pipeline.run(
            image=images,
            seed=args.seed + job.vehicle_index,
            formats=["gaussian", "mesh"],
            preprocess_image=False,
            sparse_structure_sampler_params={
                "steps": args.ss_steps,
                "cfg_strength": args.ss_guidance,
                "cfg_interval": [0.6, 1.0],
                "guidance_rescale": args.ss_guidance_rescale,
                "rescale_t": args.ss_rescale_t,
            },
            slat_sampler_params={
                "steps": args.slat_steps,
                "cfg_strength": args.slat_guidance,
                "cfg_interval": [0.6, 1.0],
                "guidance_rescale": args.slat_guidance_rescale,
                "rescale_t": args.slat_rescale_t,
            },
            mode=args.multiimage_algo,
        )
        gs = outputs["gaussian"][0]
        mesh = outputs["mesh"][0]
        base = vehicle_dir / job.vehicle_name
        glb = postprocessing_utils.to_glb(
            gs,
            mesh,
            simplify=args.mesh_simplify,
            texture_size=args.texture_size,
            verbose=False,
        )
        glb.export(base.with_suffix(".glb"))
        gs.save_ply(str(base.with_suffix(".ply")))
        save_gaussian_splat_npz(gs, base.with_suffix(".splat"))
        save_training_tensors(gs, mesh, coords, ss_noise, vehicle_dir)
        render_fixed_view_supervision(outputs, vehicle_dir / "fixed_views", args.render_resolution, logger)
        render_trajectory(outputs, vehicle_dir / "trajectory", args.render_frames, args.render_resolution)
        meta = {
            "job": asdict(job),
            "view_degrees": VIEW_DEGREES,
            "coords_shape": list(coords.shape) if coords is not None else None,
            "ss_noise_shape": list(ss_noise.shape) if ss_noise is not None else None,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(done_flag, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info("completed %s", job.vehicle_name)
    except Exception:
        logger.exception("failed %s", job.vehicle_name)
        with open(vehicle_dir / "_FAILED.txt", "w", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} failed\n")
    finally:
        torch.cuda.empty_cache()


def worker(rank: int, world_size: int, jobs: List[VehicleJob], args) -> None:
    gpu_id = args.gpus[rank]
    torch.cuda.set_device(gpu_id)
    logger = setup_logger(Path(args.output_root) / "logs", rank)
    logger.info("loading pipeline on cuda:%s", gpu_id)
    pipeline = TrellisVGGTTo3DPipeline.from_pretrained(args.weights)
    pipeline._device = torch.device(f"cuda:{gpu_id}")
    pipeline.to(pipeline._device)
    pipeline.low_vram = args.low_vram
    if hasattr(pipeline, "birefnet_model"):
        pipeline.birefnet_model.to(pipeline._device)
    shard = jobs[rank::world_size]
    logger.info("assigned %d vehicles", len(shard))
    for job in shard:
        process_job(pipeline, job, Path(args.output_root), args, logger)
    logger.info("rank finished")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output_root", default="outputs/gelly_parallel")
    parser.add_argument("--weights", default="Stable-X/trellis-vggt-v0-2")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--input_resolution", type=int, default=1024)
    parser.add_argument("--render_resolution", type=int, default=768)
    parser.add_argument("--render_frames", type=int, default=120)
    parser.add_argument("--ss_steps", type=int, default=30)
    parser.add_argument("--slat_steps", type=int, default=12)
    parser.add_argument("--ss_guidance", type=float, default=7.5)
    parser.add_argument("--slat_guidance", type=float, default=7.5)
    parser.add_argument("--ss_guidance_rescale", type=float, default=0.7)
    parser.add_argument("--slat_guidance_rescale", type=float, default=0.5)
    parser.add_argument("--ss_rescale_t", type=float, default=5.0)
    parser.add_argument("--slat_rescale_t", type=float, default=3.0)
    parser.add_argument("--mesh_simplify", type=float, default=0.95)
    parser.add_argument("--texture_size", type=int, default=1024)
    parser.add_argument("--multiimage_algo", choices=["multidiffusion", "stochastic"], default="multidiffusion")
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument("--no_preprocess", dest="preprocess", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.gpus = [int(x) for x in str(args.gpus).split(",") if x.strip() != ""]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for batch inference")
    if len(args.gpus) == 0:
        raise ValueError("at least one GPU id is required")
    jobs = list_vehicle_jobs(Path(args.data_root))
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_root) / "manifest.json", "w", encoding="utf-8") as f:
        json.dump([asdict(job) for job in jobs], f, indent=2)
    if not jobs:
        raise RuntimeError(f"no valid vehicles found under {args.data_root}")
    world_size = min(len(args.gpus), torch.cuda.device_count())
    if world_size == 1:
        worker(0, 1, jobs, args)
    else:
        mp.spawn(worker, args=(world_size, jobs, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
