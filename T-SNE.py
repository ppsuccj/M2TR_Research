import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm
import os
import argparse

import M2TR.utils.checkpoint as cu
import M2TR.utils.distributed as du
from M2TR.utils.build_helper import build_dataloader, build_dataset, build_model
from tools.utils import load_config, launch_func

def parse_args_tsne():
    parser = argparse.ArgumentParser(description="T-SNE Visualization")
    parser.add_argument("--cfg", dest="cfg_file", default="m2tr_aug.yaml", type=str)
    parser.add_argument("--shard_id", dest="shard_id", default=0, type=int)
    parser.add_argument("--lr", dest="base_lr", type=float)
    return parser.parse_args()

def visualize_tsne(local_rank, num_proc, init_method, shard_id, num_shards, backend, cfg):
    world_size = num_proc * num_shards
    rank = shard_id * num_proc + local_rank
    try:
        torch.distributed.init_process_group(
            backend=backend,
            init_method=init_method,
            world_size=world_size,
            rank=rank,
        )
    except:
        pass
    torch.cuda.set_device(local_rank)
    du.init_distributed_training(cfg)
    device = torch.device('cuda', local_rank)
    
    # 构建数据集和 Dataloader (改用训练集)
    test_dataset = build_dataset('train', cfg)
    dataloader = build_dataloader(test_dataset, 'train', cfg)
    
    # 构建模型并加载权重
    model = build_model(cfg).to(device)
    cu.load_test_checkpoint(cfg, model)
    model.eval()

    features_list = []
    labels_list = []

    if local_rank == 0:
        print("开始提取特征...")
    
    pbar = tqdm(dataloader) if local_rank == 0 else dataloader
    
    with torch.no_grad():
        for samples in pbar:
            samples = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in samples.items()}
            outputs = model(samples)
            features = outputs['features']
            
            # 由于可能使用 DistributedSampler，需用 all_gather 收集多 GPU 数据
            # 但为了简化且避免通信问题，直接建议单卡运行此脚本即可。
            features_list.append(features.cpu().numpy())
            labels_list.append(samples['bin_label'].squeeze().cpu().numpy())

    features = np.concatenate(features_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    
    if local_rank == 0:
        # 保证真图和假图数量相等，并且由于是训练集，我们限制一下最大点数以保持图形一致性
        max_points = 2000 # 如果您希望修改点数，可以更改此处
        fake_idx = np.where(labels == 0)[0]
        real_idx = np.where(labels == 1)[0]
        min_len = min(len(fake_idx), len(real_idx), max_points)
        
        # 随机采样，使其平衡
        np.random.seed(42)
        fake_idx = np.random.choice(fake_idx, min_len, replace=False)
        real_idx = np.random.choice(real_idx, min_len, replace=False)
        
        balanced_idx = np.concatenate([fake_idx, real_idx])
        features = features[balanced_idx]
        labels = labels[balanced_idx]
        
        print(f"特征提取完成，当前卡平衡后特征矩阵形状: {features.shape}")
        print("正在运行 t-SNE 降维，请稍候...")
        tsne = TSNE(n_components=2, perplexity=40, init='pca', random_state=42)
        features_2d = tsne.fit_transform(features)

        plt.figure(figsize=(10, 8))
        
        # fake=0, real=1
        fake_idx2 = labels == 0 
        real_idx2 = labels == 1 
        
        plt.scatter(features_2d[fake_idx2, 0], features_2d[fake_idx2, 1], 
                    c='salmon', label='Fake', alpha=0.7, edgecolors='w', s=50)
        plt.scatter(features_2d[real_idx2, 0], features_2d[real_idx2, 1], 
                    c='cornflowerblue', label='Real', alpha=0.7, edgecolors='w', s=50)

        plt.title('t-SNE Visualization of Deepfake Detection Features', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig('tsne_visualization.png', dpi=300)
        print("t-SNE 可视化已保存到 tsne_visualization.png")

if __name__ == '__main__':
    args = parse_args_tsne()
    cfg = load_config(args)
    
    # 修改权重路径为 best_final.pyth
    cfg['TEST']['CHECKPOINT_TEST_PATH'] = 'checkpoints/best_final.pyth'
    # 强制单卡执行，更容易画图与合并
    cfg['NUM_GPUS'] = 1
    
    launch_func(cfg=cfg, func=visualize_tsne)

