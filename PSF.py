import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms
import os
import random
import cv2
import argparse

# ==========================================
# 1. 核心数学操作：纯相位重构 (完全复刻 SPSLPhaseFilter)
# ==========================================
def extract_phase_reconstruction(img_tensor):
    """
    输入: 归一化后的图像 Tensor (B, C, H, W)
    输出: 纯相位重构的 2D 图像矩阵 (H, W)
    """
    # 1. 转换为单通道灰度表示
    gray_img = torch.mean(img_tensor, dim=1, keepdim=True)
    
    # 2. 2D离散傅里叶变换 (2D-FFT)
    X = torch.fft.fftn(gray_img, dim=(-1, -2))
    
    # 3. 仅保留相位信息 (抛弃幅度)
    phase_spectrum = torch.angle(X)
    
    # 4. 幅度置为常数(1)，结合相位重构频域信号
    reconstructed_X = torch.exp(1j * phase_spectrum)
    
    # 5. 逆傅里叶变换 (2D-iFFT) 映射回空间域
    phase_feat = torch.real(torch.fft.ifftn(reconstructed_X, dim=(-1, -2)))
    
    # 转换为 2D numpy 数组进行可视化
    recon_img = phase_feat.squeeze().cpu().numpy()
    
    # 频域重构后的极值差异较大，使用基于百分位数的稳健归一化
    p2, p98 = np.percentile(recon_img, (2, 98))
    recon_img = np.clip(recon_img, p2, p98)
    recon_img = (recon_img - np.min(recon_img)) / (np.max(recon_img) - np.min(recon_img) + 1e-8)
    
    return recon_img

# ==========================================
# 2. 批量可视化函数
# ==========================================
def visualize_multiple_phase_spectrum(img_paths, img_size=224, device='cpu'):
    # 只需基础的 ToTensor 即可，不需要做 ImageNet 的均值方差归一化
    # 因为我们要让人眼看到真实的亮度被抹除的效果
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    
    n = len(img_paths)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    
    for i, img_path in enumerate(img_paths):
        # 1. 加载原始图像
        raw_img = Image.open(img_path).convert('RGB')
        input_tensor = transform(raw_img).unsqueeze(0).to(device)
        
        # 2. 提取纯相位重构图
        phase_recon = extract_phase_reconstruction(input_tensor)
        
        # 3. 绘图 - 第一排：原图
        ax_img = axes[0, i] if n > 1 else axes[0]
        ax_img.imshow(raw_img.resize((img_size, img_size)))
        ax_img.set_title(f"Image {i+1}", fontsize=14)
        ax_img.axis('off')
        
        # 4. 绘图 - 第二排：纯相位重构图
        ax_res = axes[1, i] if n > 1 else axes[1]
        # 使用 'gray' 灰度图更能体现“结构指纹”的学术感
        im = ax_res.imshow(phase_recon, cmap='gray')
        ax_res.set_title("Phase Reconstruction", fontsize=14)
        ax_res.axis('off')
        
    plt.tight_layout()
    plt.savefig('phase_spectrum_visualization_top5.png', dpi=300, bbox_inches='tight')
    print("可视化结果已保存至: phase_spectrum_visualization_top5.png")

# ==========================================
# 3. 调用示例
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase Spectrum Visualization")
    parser.add_argument("--cfg", dest="cfg_file", default="m2tr_aug.yaml", type=str)
    parser.add_argument("--img", type=str, default="", help="你要可视化的图片，如果为空则随机从训练集抽取5张")
    parser.add_argument("--shard_id", dest="shard_id", default=0, type=int)
    parser.add_argument("--lr", dest="base_lr", type=float)
    args = parser.parse_args()
    
    # 按照已有项目的 cfg 逻辑进行加载
    from tools.utils import load_config
    cfg = load_config(args)
    
    # 自动获取合适的测试阶段分辨率
    img_size = cfg['TEST']['IMG_SIZE'] if 'TEST' in cfg and 'IMG_SIZE' in cfg['TEST'] else 224
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.img:
        if os.path.exists(args.img):
            print(f"正在分析单张图片: {args.img} ...")
            visualize_multiple_phase_spectrum([args.img], img_size=img_size, device=device)
        else:
            print(f"找不到指定的图片: {args.img}")
    else:
        # 从训练集中获取5张图片
        train_txt_path = 'FaceForensics++/splits/train_face_c23.txt'
        root_dir = 'FaceForensics++'
        
        with open(train_txt_path, 'r') as f:
            lines = f.readlines()
        
        # 提取真实存在的图片路径
        valid_paths = []
        for line in lines:
            rel_path = line.strip().split()[0]
            full_path = os.path.join(root_dir, rel_path)
            if os.path.exists(full_path):
                valid_paths.append(full_path)
        
        if len(valid_paths) == 0:
            print(f"没找到 {train_txt_path} 描述的真实图片，请检查数据集路径!")
        else:
            # 随机挑选 5 张
            sampled_paths = random.sample(valid_paths, min(5, len(valid_paths)))
            print(f"随机抽取了 {len(sampled_paths)} 张图片进行频域相位重构可视化...")
            visualize_multiple_phase_spectrum(sampled_paths, img_size=img_size, device=device)
            print("多图对比可视化结果已保存。")