import re

with open('M2TR/models/m2tr.py', 'r') as f:
    content = f.read()

spsl_code = """class SPSLPhaseFilter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 增加一个卷积层来对齐相位图和 RGB 特征的维度
        self.feature_align = nn.Sequential(
            nn.Conv2d(1, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        # 1. 转换到灰度图 (SPSL 做法)
        gray_img = torch.mean(x, dim=1, keepdim=True) 
        
        # 2. 傅里叶变换到频域
        X = torch.fft.fftn(gray_img, dim=(-1, -2))
        
        # 3. 提取相位并重构 (舍弃幅度 Amplitude)
        phase_spectrum = torch.angle(X)
        reconstructed_X = torch.exp(1j * phase_spectrum)
        
        # 4. 逆变换回空间域
        phase_feat = torch.real(torch.fft.ifftn(reconstructed_X, dim=(-1, -2)))
        
        # 5. 将 1 通道的相位图映射到与 RGB 特征相同的维度 (dim)
        return self.feature_align(phase_feat)


class FreqBlock(nn.Module):
    def __init__(self, dim, h=80, w=41, fp32fft=True): # Keep signature to avoid breaking other passes silently if not updated
        super().__init__()
        self.filter = SPSLPhaseFilter(dim) # 替换为 SPSL 逻辑
        self.feed_forward = FeedForward2D(in_channel=dim, out_channel=dim)

    def forward(self, x):
        x = x + self.feed_forward(self.filter(x))
        return x
"""

# Replace GlobalFilter and FreqBlock
content = re.sub(
    r'class GlobalFilter\(nn\.Module\):.*?(?=def attention)',
    spsl_code + '\n\n',
    content,
    flags=re.DOTALL
)

# Fix instantiation in M2TR init (if needed, though keeping the h, w args in the overridden class constructor above does no harm and is safer)
# Let's clean it properly:
content = re.sub(
    r'FreqBlock\(dim=texture_dim, h=freq_h, w=freq_w\)',
    r'FreqBlock(dim=texture_dim)',
    content
)

# remove kwargs from FreqBlock signature to be perfectly clean
content = re.sub(
    r'def __init__\(self, dim, h=80, w=41, fp32fft=True\): # Keep signature to avoid breaking other passes silently if not updated',
    r'def __init__(self, dim):',
    content
)

with open('M2TR/models/m2tr.py', 'w') as f:
    f.write(content)
