import sys
import re

file_path = '/root/code2/M2TR-Multi-modal-Multi-scale-Transformers-for-Deepfake-Detection/M2TR/models/m2tr.py'
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

# 1. 替换 ContrastiveFusionModule -> SupervisedContrastiveFusion
old_cfm = re.search(r'class ContrastiveFusionModule.*?return F\.cross_entropy\(logits, labels\)\n+', text, re.DOTALL)
if old_cfm:
    new_cfm = '''class SupervisedContrastiveFusion(nn.Module):
    def __init__(self, dim, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 128)
        )

    def forward(self, feat, labels):
        z = F.normalize(self.proj(F.adaptive_avg_pool2d(feat, 1).flatten(1)), dim=1)
        loss = torch.tensor(0.0, device=feat.device)
        if labels is not None:
            real_indices = torch.where(labels == 0)[0]
            if len(real_indices) > 1:
                real_sim = torch.matmul(z[real_indices], z[real_indices].T) / self.temperature
                loss = -torch.log(torch.exp(real_sim) / torch.exp(real_sim).sum(dim=-1)).mean()
        return loss

'''
    text = text.replace(old_cfm.group(0), new_cfm)
else:
    print("Warning: ContrastiveFusionModule not found")

# 2. 删除 StyleAdaptiveNorm
old_san = re.search(r'class StyleAdaptiveNorm.*?return out\n+', text, re.DOTALL)
if old_san: text = text.replace(old_san.group(0), '')
else: print("Warning: StyleAdaptiveNorm not found")

# 3. 删除 DomainInvariantAttention
old_dia = re.search(r'class DomainInvariantAttention.*?return domain_invariant_feat\n+', text, re.DOTALL)
if old_dia: text = text.replace(old_dia.group(0), '')
else: print("Warning: DomainInvariantAttention not found")

# 4. 删除 AdaptiveDropoutAttention
old_ada = re.search(r'class AdaptiveDropoutAttention.*?return z\n+', text, re.DOTALL)
if old_ada: text = text.replace(old_ada.group(0), '')
else: print("Warning: AdaptiveDropoutAttention not found")

# 5. 替换 CMA_Block
old_cma = re.search(r'class CMA_Block.*?(?=class CLIPViTWrapper)', text, re.DOTALL)
if old_cma:
    new_cma = '''class CMA_Block(nn.Module):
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

'''
    text = text.replace(old_cma.group(0), new_cma)
else:
    print("Warning: CMA_Block not found")

# 6. 修改 M2TR 增加模块
old_m2tr_init = re.search(r'self\.clip_branch = CLIPViTWrapper\(out_dim=texture_dim\)\n+', text)
if old_m2tr_init:
    text = text.replace(old_m2tr_init.group(0), old_m2tr_init.group(0) + '''
        # 添加监督对比学习模块拉近源域真脸特征
        self.supervised_contrastive_module = SupervisedContrastiveFusion(texture_dim)
''')
else:
    print("Warning: CLIPViTWrapper init not found")

# 7. 修改 M2TR.forward 的 signature
old_forward_sig = r'def forward\(self, x, return_losses=False\):'
new_forward_sig = 'def forward(self, x, labels=None, return_losses=False):'
text = re.sub(old_forward_sig, new_forward_sig, text)

# 修改 contrastive_losses = [] 等部分
old_loop = r'        contrastive_losses = \[\]\s+for filter_freq.*?current_feat = cma\(current_feat, combined_feat\)'
new_loop = '''        for filter_freq, filter_npr, mm_fusion, b2_attn, cma in self.layers:
            freq = filter_freq(current_feat)
            npr = filter_npr(current_feat)

            # 双分支融合
            branch1 = mm_fusion(clip_feat, freq, npr)
            branch2 = b2_attn(current_feat, torch.cat([freq, npr], dim=1))

            # 渐进式集成
            ensemble = torch.cat([branch1, branch2], dim=1)
            combined_feat = self.ensemble_fusion(ensemble)

            # cma 仅用于特征融合
            current_feat = cma(current_feat, combined_feat)'''
text = re.sub(old_loop, new_loop, text, flags=re.DOTALL)

old_return = r'        if return_losses and contrastive_losses.*?result\["contrastive_loss"\] = total_contrastive_loss'
new_return = '''        if return_losses and labels is not None:
            contrastive_loss = self.supervised_contrastive_module(current_feat, labels)
            result["contrastive_loss"] = contrastive_loss'''
text = re.sub(old_return, new_return, text, flags=re.DOTALL)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(text)
print("Patch applied successfully.")
