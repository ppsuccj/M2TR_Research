import re

with open('tools/train.py', 'r') as f:
    content = f.read()

cutmix_logic = """
        inputs = samples['img']
        labels = samples['bin_label_onehot']

        # --- 新增 CutMix 逻辑 ---
        import numpy as np
        r = np.random.rand(1)
        if r < 0.5: # 50% 概率触发
            lam = np.random.beta(1.0, 1.0)
            rand_index = torch.randperm(inputs.size(0)).cuda(non_blocking=True)
            
            def rand_bbox(size, lam):
                W = size[2]
                H = size[3]
                cut_rat = np.sqrt(1. - lam)
                cut_w = np.int64(W * cut_rat)
                cut_h = np.int64(H * cut_rat)
                cx = np.random.randint(W)
                cy = np.random.randint(H)
                bbx1 = np.clip(cx - cut_w // 2, 0, W)
                bby1 = np.clip(cy - cut_h // 2, 0, H)
                bbx2 = np.clip(cx + cut_w // 2, 0, W)
                bby2 = np.clip(cy + cut_h // 2, 0, H)
                return bbx1, bby1, bbx2, bby2
            
            bbx1, bby1, bbx2, bby2 = rand_bbox(inputs.size(), lam)
            inputs[:, :, bbx1:bbx2, bby1:bby2] = inputs[rand_index, :, bbx1:bbx2, bby1:bby2]
            
            # 重新计算真实比例
            lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (inputs.size(-1) * inputs.size(-2)))
            
            # 将label混合
            samples['bin_label'] = samples['bin_label'] * lam + samples['bin_label'][rand_index] * (1. - lam)
        # ----------------------

        with torch.amp.autocast(device_type='cuda', enabled=cfg['AMP_ENABLE']):
"""

content = re.sub(
    r'(\s+)samples = dict\(\n\s+zip\(\n\s+samples,\n\s+map\(\n\s+lambda sample: sample.cuda\(non_blocking=True\),\n\s+samples.values\(\),\n\s+\),\n\s+\)\n\s+\)\n\s+with torch.amp.autocast\(device_type=\'cuda\', enabled=cfg\[\'AMP_ENABLE\'\]\):',
    r'\1samples = dict(zip(samples, map(lambda sample: sample.cuda(non_blocking=True) if isinstance(sample, torch.Tensor) else sample, samples.values())))' + cutmix_logic,
    content
)

with open('tools/train.py', 'w') as f:
    f.write(content)
