import os
import sys
import torch
import numpy as np
import imageio
from PIL import Image
from typing import List, Tuple
import uuid
import multiprocessing as mp

# 设置环境变量以优化显存分配
os.environ['SPCONV_ALGO'] = 'native'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheels"))

from trellis.pipelines import TrellisVGGTTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils
from wheels.mast3r.model import AsymmetricMASt3R

# 数据集根目录
DATA_ROOT = "/mnt/sda/hf/MVG/gelly"
OUTPUT_ROOT = os.path.join(DATA_ROOT, "outputs")
os.makedirs(OUTPUT_ROOT, exist_ok=True)

def get_camera_poses():
    """
    根据任务要求硬编码 8 个视角的相机外参 (顺时针: 0, 45, 315, 90, 180, 135, 225, 270)
    这里假设相机围绕物体旋转，使用简化的旋转矩阵。
    """
    angles_deg = [0, 45, 315, 90, 180, 135, 225, 270]
    poses = []
    radius = 2.5 # 假设半径
    
    for angle in angles_deg:
        rad = np.deg2rad(angle)
        # 简单的绕 Y 轴旋转
        c, s = np.cos(rad), np.sin(rad)
        R = np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])
        T = np.array([radius * s, 0, radius * c])
        
        # 构建 4x4 外参矩阵 (World to Camera)
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = R.T
        extrinsic[:3, 3] = -R.T @ T
        poses.append(extrinsic.astype(np.float32))
        
    return torch.tensor(np.stack(poses))

def process_car_model(car_folder_path, gpu_id):
    """
    处理单个车型文件夹下的所有车辆（每 8 张图一组）
    """
    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] 正在初始化模型...")
    
    # 加载模型到指定 GPU
    pipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
    pipeline._device = torch.device(device)
    pipeline.low_vram = False # 4卡 A6000 显存充足，关闭低显存模式以提升速度
    pipeline.to(device)
    
    mast3r_model = AsymmetricMASt3R.from_pretrained("naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric").eval().to(device)

    # 获取图片文件并排序
    image_files = sorted([f for f in os.listdir(car_folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    # 每 8 张图为一辆车
    num_cars = len(image_files) // 8
    
    for i in range(num_cars):
        batch_images = image_files[i*8 : (i+1)*8]
        car_id = f"{os.path.basename(car_folder_path)}_car_{i}"
        output_dir = os.path.join(OUTPUT_ROOT, car_id)
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"[GPU {gpu_id}] 正在处理 {car_id} ...")
        
        # 加载并预处理图像
        pil_images = []
        for img_name in batch_images:
            img_path = os.path.join(car_folder_path, img_name)
            img = Image.open(img_path).convert("RGBA")
            # 预处理：调整大小并去背景（此处简化，实际应调用 pipeline.preprocess_image）
            W, H = img.size
            img = img.resize((int(W / H * 512), 512))
            pil_images.append(pipeline.preprocess_image(img))
            
        try:
            # 1. 生成 3D 资产
            outputs, _, _ = pipeline.run(
                image=pil_images,
                seed=42,
                formats=["gaussian", "mesh"],
                preprocess_image=False,
                sparse_structure_sampler_params={"steps": 30, "cfg_strength": 7.5},
                slat_sampler_params={"steps": 12, "cfg_strength": 7.5},
                mode="multidiffusion"
            )
            
            gs = outputs['gaussian'][0]
            mesh = outputs['mesh'][0]
            
            # 2. 导出 GLB
            glb_path = os.path.join(output_dir, "mesh.glb")
            glb = postprocessing_utils.to_glb(gs, mesh, simplify=0.95, texture_size=1024, verbose=False)
            glb.export(glb_path)
            
            # 3. 导出 Splat (Ply)
            splat_path = os.path.join(output_dir, "gaussian.splat")
            gs.save_ply(splat_path.replace(".splat", ".ply"))
            
            # 4. 渲染轨迹视频
            video_color = render_utils.render_video(gs, num_frames=120)['color']
            video_path = os.path.join(output_dir, "preview.mp4")
            imageio.mimsave(video_path, video_color, fps=15)
            
            print(f"[GPU {gpu_id}] {car_id} 处理完成。")
            
        except Exception as e:
            print(f"[GPU {gpu_id}] 处理 {car_id} 时出错: {e}")
            
    # 清理显存
    del pipeline, mast3r_model
    torch.cuda.empty_cache()

def worker(gpu_id, car_folders):
    """
    多进程工作函数
    """
    for folder in car_folders:
        process_car_model(folder, gpu_id)

if __name__ == "__main__":
    # 扫描数据集目录
    car_models = [os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))]
    
    if not car_models:
        print("未在数据根目录下找到车型文件夹。")
        sys.exit(1)
        
    num_gpus = 4
    # 将任务均匀分配给 4 张卡
    chunks = np.array_split(car_models, num_gpus)
    
    processes = []
    for i in range(num_gpus):
        p = mp.Process(target=worker, args=(i, list(chunks[i])))
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
        
    print("所有任务已完成。")
