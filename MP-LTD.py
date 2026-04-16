import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms
import cv2
import argparse
import M2TR.utils.checkpoint as cu
from M2TR.utils.build_helper import build_model
from tools.utils import load_config

# ==========================================
# 1. 定义可视化辅助函数
# ==========================================
def process_feature_map(feat_tensor):
    """
    将高维特征图转换为 2D 热力图
    逻辑：取所有通道绝对值的平均值，代表该空间的残差能量强度，并归一化到 [0, 1]
    """
    # 取通道维度的绝对值平均 (B, C, H, W) -> (B, 1, H, W)
    heatmap = torch.mean(torch.abs(feat_tensor), dim=1, keepdim=True)
    heatmap = heatmap.squeeze().cpu().numpy() # 转换为 2D numpy 数组
    
    # 归一化到 0-1 之间，便于可视化
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap) + 1e-8)
    return heatmap

def interpolate_func_vis(img_tensor, factor):
    """复现 NPRBranch 中的降采样再上采样逻辑"""
    target_size = img_tensor.shape[2:]
    downsampled = F.interpolate(img_tensor, scale_factor=factor, mode='nearest')
    return F.interpolate(downsampled, size=target_size, mode='nearest')

# ==========================================
# 2. 核心提取与可视化函数
# ==========================================
def visualize_difference_domain(model, img_path, cfg, device='cuda'):
    model.eval()
    img_size = cfg['TEST']['IMG_SIZE'] if 'TEST' in cfg and 'IMG_SIZE' in cfg['TEST'] else 224
    
    # 标准预处理 (需根据你的实际情况调整)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载图像
    raw_img = Image.open(img_path).convert('RGB')
    input_tensor = transform(raw_img).unsqueeze(0).to(device)
    
    # 准备 Hook 截获 NPRBranch 的输入
    npr_input_feat = None
    def hook_fn(module, input, output):
        nonlocal npr_input_feat
        # input 是一个 tuple，取第一个元素
        npr_input_feat = input[0].detach()

    # 尝试找到 NPRBranch 所在的正确路径（兼容单卡/多卡模型结构）
    target_module = None
    if hasattr(model, 'module') and hasattr(model.module, 'model') and hasattr(model.module.model, 'layers'):
        target_module = model.module.model.layers[0][1]
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        target_module = model.model.layers[0][1]
    elif hasattr(model, 'layers'):
        target_module = model.layers[0][1]
    
    if target_module is None:
        raise ValueError("未能找到模型中的 NPRBranch，请检查模型结构！")

    # 注册 Hook 截获第一层的 NPRBranch
    hook_handle = target_module.register_forward_hook(hook_fn)
    
    # 前向传播触发 Hook
    with torch.no_grad():
        # 你的模型输入要求是一个 dict
        _ = model({"img": input_tensor})
        
    hook_handle.remove() # 提取完毕移除 hook
    
    if npr_input_feat is None:
        raise ValueError("未能成功截获特征，请检查 Hook 挂载路径！")

    # ==========================================
    # 3. 手动复现 NPRBranch 逻辑并提取中间变量
    # ==========================================
    # 1. 实例归一化
    in_norm = torch.nn.InstanceNorm2d(npr_input_feat.shape[1], affine=False).to(device)
    x_norm = in_norm(npr_input_feat)
    
    # 2. 多尺度噪声提取
    feat_down05 = interpolate_func_vis(x_norm, 0.5)
    feat_down025 = interpolate_func_vis(x_norm, 0.25)
    
    res05 = x_norm - feat_down05
    res025 = x_norm - feat_down025
    npr_img = (res05 + res025) * 0.5 * (2.0 / 3.0)
    
    # ==========================================
    # 4. 绘图展示
    # ==========================================
    # 将 Tensor 转为 2D 能量热力图
    maps = {
        "1. Input Feature (x_norm)": process_feature_map(x_norm),
        "2. Downsampled 0.5": process_feature_map(feat_down05),
        "3. Residual 0.5 (res05)": process_feature_map(res05),
        "4. Residual 0.25 (res025)": process_feature_map(res025),
        "5. Final Fused Noise (npr_img)": process_feature_map(npr_img)
    }
    
    fig, axes = plt.subplots(1, 6, figsize=(24, 4))
    
    # 绘制原始参考图
    axes[0].imshow(raw_img.resize((img_size, img_size)))
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # 绘制各个特征阶段
    for ax, (title, heatmap) in zip(axes[1:], maps.items()):
        # 将低分辨率的特征图上采样放大以便于观看
        heatmap_resized = cv2.resize(heatmap, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
        # 使用 magma 或 viridis 伪彩色，越亮代表残差能量越大
        im = ax.imshow(heatmap_resized, cmap='magma')
        ax.set_title(title, fontsize=12)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
    plt.tight_layout()
    # plt.savefig('npr_difference_domain_visualization.png', dpi=300)
    # print("可视化结果已保存至: npr_difference_domain_visualization.png")

def visualize_multiple_difference_domain(model, img_paths, cfg, device='cuda'):
    model.eval()
    img_size = cfg['TEST']['IMG_SIZE'] if 'TEST' in cfg and 'IMG_SIZE' in cfg['TEST'] else 224
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    n = len(img_paths)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    
    for i, img_path in enumerate(img_paths):
        # 加载图像
        raw_img = Image.open(img_path).convert('RGB')
        input_tensor = transform(raw_img).unsqueeze(0).to(device)
        
        npr_input_feat = None
        def hook_fn(module, input, output):
            nonlocal npr_input_feat
            npr_input_feat = input[0].detach()

        target_module = None
        if hasattr(model, 'module') and hasattr(model.module, 'model') and hasattr(model.module.model, 'layers'):
            target_module = model.module.model.layers[0][1]
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            target_module = model.model.layers[0][1]
        elif hasattr(model, 'layers'):
            target_module = model.layers[0][1]
        
        hook_handle = target_module.register_forward_hook(hook_fn)
        
        with torch.no_grad():
            _ = model({"img": input_tensor})
            
        hook_handle.remove()
        
        # 复现 NPRBranch 逻辑
        in_norm = torch.nn.InstanceNorm2d(npr_input_feat.shape[1], affine=False).to(device)
        x_norm = in_norm(npr_input_feat)
        
        feat_down05 = interpolate_func_vis(x_norm, 0.5)
        feat_down025 = interpolate_func_vis(x_norm, 0.25)
        
        res05 = x_norm - feat_down05
        res025 = x_norm - feat_down025
        npr_img = (res05 + res025) * 0.5 * (2.0 / 3.0)
        
        # 提取最终残差层特征热力图
        heatmap_npr = process_feature_map(npr_img)
        heatmap_resized = cv2.resize(heatmap_npr, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
        
        # 绘图 - 第一排：原图
        ax_img = axes[0, i] if n > 1 else axes[0]
        ax_img.imshow(raw_img.resize((img_size, img_size)))
        ax_img.set_title(f"Image {i+1}", fontsize=14)
        ax_img.axis('off')
        
        # 绘图 - 第二排：差异域残差图
        ax_res = axes[1, i] if n > 1 else axes[1]
        im = ax_res.imshow(heatmap_resized, cmap='magma')
        ax_res.set_title("Residual Noise", fontsize=14)
        ax_res.axis('off')
        
    plt.tight_layout()
    plt.savefig('npr_difference_domain_visualization_top5.png', dpi=300)
    print("可视化结果已保存至: npr_difference_domain_visualization_top5.png")


# ==========================================
# 5. 调用示例
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Difference Domain Visualization")
    parser.add_argument("--cfg", dest="cfg_file", default="m2tr_aug.yaml", type=str)
    parser.add_argument("--img", type=str, default="", help="你要可视化的图片，如果为空则随机从训练集抽取5张")
    parser.add_argument("--shard_id", dest="shard_id", default=0, type=int)
    parser.add_argument("--lr", dest="base_lr", type=float)
    args = parser.parse_args()
    
    # 按照已有项目的 cfg 逻辑进行加载
    cfg = load_config(args)
    # 使用最佳测试权重
    cfg['TEST']['CHECKPOINT_TEST_PATH'] = 'checkpoints/best_final.pyth'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 构建并加载模型
    print("构建模型并加载预训练权重...")
    model = build_model(cfg).to(device)
    cu.load_test_checkpoint(cfg, model)
    model.eval()
    
    import random
    import os

    if args.img:
        print(f"正在分析单张图片: {args.img} ...")
        visualize_difference_domain(model, args.img, cfg, device=device)
        print("单张图完整可视化结果已保存。")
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
            print(f"随机抽取了 {len(sampled_paths)} 张图片进行对比可视化...")
            visualize_multiple_difference_domain(model, sampled_paths, cfg, device=device)
            print("多图对比可视化结果已保存。")