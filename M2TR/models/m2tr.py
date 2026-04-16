import math

import torch

import torch.fft

import torch.nn as nn

import torch.nn.functional as F

from transformers import CLIPVisionModel



from M2TR.utils.registries import MODEL_REGISTRY

from .base import BaseNetwork

from .xception import Xception

from .efficientnet import EfficientNet

from .modules.head import Classifier2D, Localizer

from .modules.transformer_block import FeedForward2D



# --- 子模块定义 ---



class NPRBranch(nn.Module):
    def __init__(self, in_ch=3, out_ch=128):
        super(NPRBranch, self).__init__()
        
        # 使用 InstanceNorm 替换部分 BN，增强对不同数据集风格的鲁棒性
        self.in_norm = nn.InstanceNorm2d(in_ch, affine=False)
        
        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1, bias=False),  # 去除 stride=2
            nn.GroupNorm(8, 64), # GroupNorm 是 BN 和 IN 的折中，泛化性极佳
            nn.ReLU(inplace=True)  # 去除 MaxPool2d，保持空间分辨率不变
        )
        
        self.layer = nn.Sequential(
            nn.Conv2d(64, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def interpolate_func(self, img, factor):
        target_size = img.shape[2:]
        downsampled = F.interpolate(img, scale_factor=factor, mode='nearest')
        return F.interpolate(downsampled, size=target_size, mode='nearest')

    def forward(self, x):
        # 1. 首先进行实例归一化，抹除不同数据集的色调差异
        x_norm = self.in_norm(x)
        
        # 2. 多尺度噪声提取 (0.5 + 0.25)
        res05 = x_norm - self.interpolate_func(x_norm, 0.5)
        res025 = x_norm - self.interpolate_func(x_norm, 0.25)
        npr_img = (res05 + res025) * 0.5
        
        # 3. 增强残差强度
        npr_img = npr_img * (2.0 / 3.0)
        
        x_feat = self.conv_stem(npr_img)
        x_feat = self.layer(x_feat)
        return x_feat



class SPSLPhaseFilter(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.feature_align = nn.Sequential(

            nn.Conv2d(1, dim, kernel_size=3, padding=1),

            nn.BatchNorm2d(dim),

            nn.LeakyReLU(0.2, inplace=True)

        )



    def forward(self, x):

        gray_img = torch.mean(x, dim=1, keepdim=True)

        X = torch.fft.fftn(gray_img, dim=(-1, -2))

        phase_spectrum = torch.angle(X)

        reconstructed_X = torch.exp(1j * phase_spectrum)

        phase_feat = torch.real(torch.fft.ifftn(reconstructed_X, dim=(-1, -2)))

        return self.feature_align(phase_feat)



class FreqMagPhaseFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.phase_filter = SPSLPhaseFilter(dim)

        # 改进 1：幅度谱处理引入 InstanceNorm，抹除绝对能量差异
        self.mag_filter = nn.Sequential(
            nn.Conv2d(1, dim // 2, 3, padding=1),
            nn.InstanceNorm2d(dim // 2), # 泛化性关键：归一化能量分布
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 改进 2：引入自适应融合权重，而不是简单的拼接
        # 让模型自己学习在不同质量的图像下，该看相位还是看幅度
        self.fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim + dim // 2, 2, 1), 
            nn.Softmax(dim=1)
        )

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(dim + dim // 2, dim, 1),
            nn.GroupNorm(8, dim), # 使用 GN 增强泛化
            nn.ReLU(inplace=True)
        )
        self.ffn = FeedForward2D(dim, dim)

    def forward(self, x):
        gray = torch.mean(x, dim=1, keepdim=True)
        X = torch.fft.fftn(gray, dim=(-1, -2))

        # 相位处理
        # SPSLPhaseFilter 内部已经做了完整的灰度化和纯相位重建，这里直接传入原始 x
        phase_feat = self.phase_filter(x) 

        # 幅度处理
        mag = torch.abs(X)
        log_mag = torch.log(mag + 1e-5)
        # 归一化 log_mag 的均值和方差，防止模型记住特定数据集的亮度/对比度
        log_mag = (log_mag - log_mag.mean()) / (log_mag.std() + 1e-5)
        mag_feat = self.mag_filter(log_mag)

        # 改进 3：门控融合
        combined = torch.cat([phase_feat, mag_feat], dim=1)
        gate = self.fusion_gate(combined)
        
        # 动态加权（防止幅度谱在高质量/低质量切换时干扰相位特征）
        fused = combined * torch.cat([
            gate[:, 0:1].expand_as(phase_feat),
            gate[:, 1:2].expand_as(mag_feat)
        ], dim=1)

        return x + self.ffn(self.fusion_conv(fused))



class FreqBlock(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.filter = SPSLPhaseFilter(dim)

        self.feed_forward = FeedForward2D(in_channel=dim, out_channel=dim)



    def forward(self, x):

        x = x + self.feed_forward(self.filter(x))

        return x



class AdaptiveGatedFusion(nn.Module):
    def __init__(self, c_rgb, c_phase, c_npr, reduction=16):
        super().__init__()
        self.c_total = c_rgb + c_phase + c_npr

        # 多尺度池化: (1x1), (2x2), (4x4)分别产生的元素数 1, 4, 16 -> 每层共 21 个元素
        # 乘以输入特征图深度 self.c_total -> 使得 gate_in_dim = c_total * 21
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(s) for s in [1, 2, 4]
        ])

        gate_in_dim = self.c_total * 21

        # 门控网络
        d = max(self.c_total // reduction, 32)
        self.gate = nn.Sequential(
            nn.Linear(gate_in_dim, d),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(d, 3)
        )



        # 特征压缩

        self.compress = nn.Sequential(

            nn.Conv2d(self.c_total, c_rgb, 1, bias=False),

            nn.BatchNorm2d(c_rgb),

            nn.ReLU(inplace=True)

        )



        # 通道注意力

        self.channel_attn = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(c_rgb, c_rgb // 8, 1),

            nn.ReLU(inplace=True),

            nn.Conv2d(c_rgb // 8, c_rgb, 1),

            nn.Sigmoid()

        )



    def forward(self, f_rgb, f_phase, f_npr):

        # 尺寸对齐

        target_size = f_rgb.shape[2:]

        if f_phase.shape[2:] != target_size:

            f_phase = F.interpolate(f_phase, target_size, mode='bilinear', align_corners=False)

        if f_npr.shape[2:] != target_size:

            f_npr = F.interpolate(f_npr, target_size, mode='bilinear', align_corners=False)



        # 多尺度特征提取

        multi_scale_feats = []

        for f in [f_rgb, f_phase, f_npr]:

            scale_feats = []

            for pool in self.pools:

                pooled = pool(f).flatten(1)

                scale_feats.append(pooled)

            multi_scale_feats.append(torch.cat(scale_feats, dim=1))



        # 计算自适应权重（带温度缩放）

        combined = torch.cat(multi_scale_feats, dim=1)

        logits = self.gate(combined)

        weights = F.softmax(logits / 0.5, dim=1)  # 温度=0.5



        # 加权融合

        fused = torch.cat([

            f_rgb * weights[:, 0:1, None, None],

            f_phase * weights[:, 1:2, None, None],

            f_npr * weights[:, 2:3, None, None]

        ], dim=1)



        # 通道注意力

        out = self.compress(fused)

        out = out * self.channel_attn(out)



        return out



class SupervisedContrastiveFusion(nn.Module):
    def __init__(self, dim, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 128) # 降维到嵌入空间计算对比损失
        )

    def forward(self, feat, labels):
        """
        Args:
            feat: 融合后的特征 [B, C, H, W]
            labels: 真假标签 [B] (0: Real, 1: Fake)
        """
        z = F.normalize(self.proj(F.adaptive_avg_pool2d(feat, 1).flatten(1)), dim=1)
        
        # 核心逻辑：我们只希望拉近源域中“真脸 (Real)”的距离
        # 因为跨库设定中没有目标域标签，且不用目标域数据
        loss = torch.tensor(0.0, device=feat.device)
        if labels is not None:
            real_indices = torch.where(labels == 0)[0]
            if len(real_indices) > 1:
                # 仅对 batch 内的真脸计算对比损失，使其在特征空间聚拢
                real_sim = torch.matmul(z[real_indices], z[real_indices].T) / self.temperature
                # 简单实现版 InfoNCE 对角线排除逻辑
                loss = -torch.log(torch.exp(real_sim) / torch.exp(real_sim).sum(dim=-1)).mean()
                
        return loss



class MultiModalFusion(nn.Module):

    def __init__(self, c_rgb, c_phase, c_npr, reduction=16):

        super(MultiModalFusion, self).__init__()

        self.adaptive_fusion = AdaptiveGatedFusion(c_rgb, c_phase, c_npr, reduction)



    def forward(self, f_rgb, f_phase, f_npr):

        return self.adaptive_fusion(f_rgb, f_phase, f_npr)



class MultiScaleAttention(nn.Module):
    """多尺度注意力机制 - 增强对不同分辨率的适应性"""
    def __init__(self, in_channel, hidden_channel, num_scales=3):
        super().__init__()
        self.num_scales = num_scales

        # 多尺度查询、键、值投影
        self.q_proj = nn.ModuleList([
            nn.Conv2d(in_channel, hidden_channel, 1) for _ in range(num_scales)
        ])
        self.k_proj = nn.ModuleList([
            nn.Conv2d(in_channel, hidden_channel, 1) for _ in range(num_scales)
        ])
        self.v_proj = nn.ModuleList([
            nn.Conv2d(in_channel, hidden_channel, 1) for _ in range(num_scales)
        ])

        # 多尺度池化因子
        self.scale_factors = [1, 2, 4][:num_scales]

        # 跨尺度融合
        self.scale_fusion = nn.Sequential(
            nn.Conv2d(hidden_channel * num_scales, hidden_channel, 1),
            nn.GroupNorm(8, hidden_channel),
            nn.ReLU(inplace=True)
        )

        self.scale = hidden_channel ** -0.5

    def forward(self, q_feat, k_feat, v_feat):
        b, c, h, w = q_feat.size()

        # 多尺度注意力计算
        scale_outputs = []
        for i in range(self.num_scales):
            # 降采样
            if self.scale_factors[i] != 1:
                q_down = F.interpolate(q_feat, scale_factor=1/self.scale_factors[i], mode='bilinear', align_corners=False)
                k_down = F.interpolate(k_feat, scale_factor=1/self.scale_factors[i], mode='bilinear', align_corners=False)
                v_down = F.interpolate(v_feat, scale_factor=1/self.scale_factors[i], mode='bilinear', align_corners=False)
            else:
                q_down, k_down, v_down = q_feat, k_feat, v_feat

            # 计算当前尺度的空间尺寸
            down_h = h // self.scale_factors[i]
            down_w = w // self.scale_factors[i]
            down_size = down_h * down_w

            # 注意力计算
            q = self.q_proj[i](q_down).view(b, -1, down_size).transpose(-2, -1)
            k = self.k_proj[i](k_down).view(b, -1, down_size)
            v = self.v_proj[i](v_down).view(b, -1, down_size).transpose(-2, -1)

            attn = torch.matmul(q, k) * self.scale
            m = attn.softmax(dim=-1)
            z = torch.matmul(m, v).transpose(-2, -1).reshape(b, -1, down_h, down_w)

            # 恢复尺寸
            if self.scale_factors[i] != 1:
                z = F.interpolate(z, size=(h, w), mode='bilinear', align_corners=False)

            scale_outputs.append(z)

        # 融合多尺度输出
        multi_scale_out = torch.cat(scale_outputs, dim=1)
        return self.scale_fusion(multi_scale_out)

class CMA_Block(nn.Module):
    def __init__(self, in_channel, hidden_channel, out_channel):
        super(CMA_Block, self).__init__()
        
        # 1. 保留 Multi-Scale Attention (核心：应对缩放)
        self.multi_scale_attn = MultiScaleAttention(in_channel, hidden_channel, num_scales=3)
        
        # 2. 保留 Baseline Attention (核心：稳住基本盘)
        self.q_proj = nn.Conv2d(in_channel, hidden_channel, 1)
        self.k_proj = nn.Conv2d(in_channel, hidden_channel, 1)
        self.v_proj = nn.Conv2d(in_channel, hidden_channel, 1)
        self.scale = hidden_channel ** -0.5

        # 3. 简化后的融合层
        self.attention_fusion = nn.Sequential(
            nn.Conv2d(hidden_channel * 2, hidden_channel, 1), 
            nn.GroupNorm(8, hidden_channel),
            nn.ReLU(inplace=True)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(hidden_channel, out_channel, 1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 4. 可学习的残差缩放因子 (初始化为 0)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, rgb, extra_feat):
        b, c, h, w = rgb.size()

        # 分支 1: Multi-Scale
        attn1 = self.multi_scale_attn(rgb, extra_feat, extra_feat)

        # 分支 2: Baseline
        q = self.q_proj(rgb).view(b, -1, h*w).transpose(-2, -1)
        k = self.k_proj(extra_feat).view(b, -1, h*w)
        v = self.v_proj(extra_feat).view(b, -1, h*w).transpose(-2, -1)
        m = (torch.matmul(q, k) * self.scale).softmax(dim=-1)
        attn2 = torch.matmul(m, v).transpose(-2, -1).reshape(b, -1, h, w)

        # 融合
        fused_attn = self.attention_fusion(torch.cat([attn1, attn2], dim=1))
        
        # 第三步应用：带控制的残差连接
        out = rgb + self.gamma * self.conv4(fused_attn)

        return out



class CLIPViTWrapper(nn.Module):

    def __init__(self, model_name="openai/clip-vit-base-patch16", out_dim=256):

        super().__init__()

        self.vit = CLIPVisionModel.from_pretrained(model_name)

        for param in self.vit.parameters():

            param.requires_grad = False

        self.proj = nn.Sequential(

            nn.Conv2d(768, out_dim, kernel_size=1),

            nn.BatchNorm2d(out_dim),

            nn.ReLU(inplace=True)

        )



    def forward(self, x):

        if x.shape[-1] != 224:

            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        outputs = self.vit(x, output_hidden_states=True)

        last_hidden_state = outputs.last_hidden_state[:, 1:, :]

        b, l, d = last_hidden_state.shape

        feat_size = int(math.sqrt(l))

        feat = last_hidden_state.transpose(1, 2).reshape(b, d, feat_size, feat_size)

        return self.proj(feat)



class Branch2CrossAttn(nn.Module):
    def __init__(self, c_in_q, c_in_kv, dim):
        super().__init__()
        self.q_proj = nn.Conv2d(c_in_q, dim, 1)
        self.k_proj = nn.Conv2d(c_in_kv, dim, 1)
        self.v_proj = nn.Conv2d(c_in_kv, dim, 1)
        self.scale = dim ** -0.5

    def forward(self, rgb, extra_feat):
        b, c, h, w = rgb.size()
        q = self.q_proj(rgb).view(b, -1, h*w).transpose(-2, -1)
        k = self.k_proj(extra_feat).view(b, -1, h*w)
        v = self.v_proj(extra_feat).view(b, -1, h*w).transpose(-2, -1)

        attn = torch.matmul(q, k) * self.scale
        m = attn.softmax(dim=-1)
        z = torch.matmul(m, v).transpose(-2, -1).reshape(b, -1, h, w)
        return rgb + z

# --- 主模型定义 ---



@MODEL_REGISTRY.register()

class M2TR(BaseNetwork):

    def __init__(self, model_cfg):

        super(M2TR, self).__init__()

        img_size = model_cfg["IMG_SIZE"]

        backbone = model_cfg["BACKBONE"]

        texture_layer = model_cfg["TEXTURE_LAYER"]

        feature_layer = model_cfg["FEATURE_LAYER"]

        depth = model_cfg["DEPTH"]

        num_classes = model_cfg["NUM_CLASSES"]

        drop_ratio = model_cfg["DROP_RATIO"]

        has_decoder = model_cfg["HAS_DECODER"]



        if "xception" in backbone:

            self.model = Xception(num_classes)

        elif backbone.split("-")[0] == "efficientnet":

            self.model = EfficientNet({'NAME': backbone, 'PRETRAINED': True})



        self.texture_layer = texture_layer

        self.feature_layer = feature_layer



        with torch.no_grad():

            dummy_input = {"img": torch.zeros(1, 3, img_size, img_size)}

            layers = self.model(dummy_input)

       

        texture_dim = layers[self.texture_layer].shape[1]

        feature_dim = layers[self.feature_layer].shape[1]



        self.clip_branch = CLIPViTWrapper(out_dim=texture_dim)

        # 添加监督对比学习模块，在跨库中通过真假标签拉近源域的真脸特征
        self.supervised_contrastive_module = SupervisedContrastiveFusion(texture_dim)

        # 改进的多层融合架构

        self.layers = nn.ModuleList([

            nn.ModuleList([

                FreqMagPhaseFusion(dim=texture_dim),  # 使用幅度-相位联合融合

                NPRBranch(in_ch=texture_dim, out_ch=texture_dim),

                MultiModalFusion(c_rgb=texture_dim, c_phase=texture_dim, c_npr=texture_dim),  # 使用自适应门控融合
                
                Branch2CrossAttn(c_in_q=texture_dim, c_in_kv=texture_dim * 2, dim=texture_dim), # 为 branch2 独立定义的 cross attention

                CMA_Block(texture_dim, texture_dim, texture_dim),  # 增强的跨模态注意力

            ]) for _ in range(depth)

        ])



        # 多分支集成融合

        self.ensemble_fusion = nn.Sequential(

            nn.Conv2d(texture_dim * 2, texture_dim, 1),

            nn.BatchNorm2d(texture_dim),

            nn.ReLU(inplace=True)

        )



        # 最终特征投影

        self.final_proj = nn.Sequential(

            nn.Linear(feature_dim + texture_dim, feature_dim + texture_dim),

            nn.ReLU(inplace=True),

            nn.Dropout(drop_ratio)

        )



        self.classifier = Classifier2D(feature_dim + texture_dim, num_classes, drop_ratio, "sigmoid")

        self.has_decoder = has_decoder

        if self.has_decoder:

            self.decoder = Localizer(texture_dim, 1)



    def forward(self, x, labels=None, return_losses=False):

        img_input = x["img"]
        
        # 尝试自动从 x 中获取 bin_label（兼容当前系统的 train loop）
        if labels is None and "bin_label" in x:
            labels = x["bin_label"]

        B = img_input.size(0)



        # 1. 正常跑一遍 Backbone 得到所有层特征

        backbone_outputs = self.model(x)

        base_rgb = backbone_outputs[self.texture_layer]

        final_raw_feat = backbone_outputs[self.feature_layer]



        # 2. 提取 CLIP 结构特征

        clip_feat = self.clip_branch(img_input)



        # 3. 在侧边分支进行多模态融合

        current_feat = F.interpolate(base_rgb, size=(14, 14), mode='bilinear', align_corners=False)



        for filter_freq, filter_npr, mm_fusion, b2_attn, cma in self.layers:

            freq = filter_freq(current_feat)

            npr = filter_npr(current_feat)



            # 双分支融合

            branch1 = mm_fusion(clip_feat, freq, npr)

            branch2 = b2_attn(current_feat, torch.cat([freq, npr], dim=1))



            # 渐进式集成

            ensemble = torch.cat([branch1, branch2], dim=1)

            combined_feat = self.ensemble_fusion(ensemble)



            # cma 仅用于特征融合
            current_feat = cma(current_feat, combined_feat)



        # 4. 特征对齐与融合拼接

        m2tr_global = F.adaptive_avg_pool2d(current_feat, (1, 1)).view(B, -1)

        backbone_global = F.adaptive_avg_pool2d(final_raw_feat, (1, 1)).view(B, -1)



        # 拼接 Backbone 和 注入的多模态网络特征

        final_features = torch.cat([backbone_global, m2tr_global], dim=1)



        # 最终特征投影

        final_features = self.final_proj(final_features)



        logits = self.classifier(final_features)



        mask = self.decoder(current_feat).squeeze(-1) if self.has_decoder else None



        result = {"logits": logits, "mask": mask, "features": final_features}



        if return_losses and labels is not None:
            # 仅在需要返回损失并且有标签时计算监督对比损失
            contrastive_loss = self.supervised_contrastive_module(current_feat, labels)
            result["contrastive_loss"] = contrastive_loss

        return result



if __name__ == "__main__":

    # 测试用的 Mock 配置

    mock_cfg = {

        "IMG_SIZE": 224,

        "BACKBONE": "xception",

        "TEXTURE_LAYER": "block2",

        "FEATURE_LAYER": "block12",

        "DEPTH": 2,

        "NUM_CLASSES": 1,

        "DROP_RATIO": 0.5,

        "HAS_DECODER": False

    }

    model = M2TR(mock_cfg).cuda()

    print("Model initialized successfully!")