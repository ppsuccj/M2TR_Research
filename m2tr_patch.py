import re

with open('M2TR/models/m2tr.py', 'r') as f:
    content = f.read()

npr_modules = """class NPRBranch(nn.Module):
    def __init__(self, in_ch=3, out_ch=128):
        super(NPRBranch, self).__init__()
        
        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.layer = nn.Sequential(
            nn.Conv2d(64, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def interpolate_func(self, img, factor):
        return F.interpolate(
            F.interpolate(img, scale_factor=factor, mode='nearest'), 
            scale_factor=1/factor, mode='nearest'
        )

    def forward(self, x):
        npr_img = x - self.interpolate_func(x, 0.5)
        npr_img = npr_img * (2.0 / 3.0) 
        x_feat = self.conv_stem(npr_img)
        x_feat = self.layer(x_feat)
        return x_feat

class MultiModalFusion(nn.Module):
    def __init__(self, c_rgb, c_phase, c_npr, reduction=16):
        super(MultiModalFusion, self).__init__()
        self.c_total = c_rgb + c_phase + c_npr
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        d = max(self.c_total // reduction, 32)
        self.fc = nn.Sequential(
            nn.Linear(self.c_total, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, 3)
        )
        
        self.softmax = nn.Softmax(dim=1)

    def forward(self, f_rgb, f_phase, f_npr):
        batch_size = f_rgb.size(0)
        
        target_size = f_rgb.size()[2:]
        f_phase = F.interpolate(f_phase, size=target_size, mode='bilinear', align_corners=False)
        f_npr = F.interpolate(f_npr, size=target_size, mode='bilinear', align_corners=False)
        
        v_rgb = self.avg_pool(f_rgb).view(batch_size, -1)
        v_phase = self.avg_pool(f_phase).view(batch_size, -1)
        v_npr = self.avg_pool(f_npr).view(batch_size, -1)
        
        v_combined = torch.cat([v_rgb, v_phase, v_npr], dim=1)
        
        weights = self.softmax(self.fc(v_combined))
        
        f_rgb = f_rgb * weights[:, 0].view(batch_size, 1, 1, 1)
        f_phase = f_phase * weights[:, 1].view(batch_size, 1, 1, 1)
        f_npr = f_npr * weights[:, 2].view(batch_size, 1, 1, 1)
        
        return torch.cat([f_rgb, f_phase, f_npr], dim=1)

"""

# Insert modules before Classifier2D
content = re.sub(
    r'class Classifier2D',
    npr_modules + 'class Classifier2D',
    content
)

# In M2TR.__init__:
# We need to add NPRBranch and MultiModalFusion instances.
# And adjust Classifier2D input dimension.
m2tr_init_replacement = """        self.has_decoder = has_decoder
        if self.has_decoder:
            self.decoder = Localizer(texture_dim, 1)
        
        # --- Multi-Modal Enhancements ---
        # 1. SPSL Phase structure is dynamically computed inside layers, but we'll extract it in forward.
        # 2. NPR Branch
        self.npr_branch = NPRBranch(in_ch=3, out_ch=128)
        
        # 3. Dynamic Fusion Layer
        # M2TR Backbone usually yields feature_dim (e.g. 1792 for b4), texture_dim (e.g. 256 or 32 for filters), and npr is 128
        self.fusion_layer = MultiModalFusion(c_rgb=feature_dim, c_phase=texture_dim, c_npr=128)
        
        self.classifier = Classifier2D(
            feature_dim + texture_dim + 128, num_classes, drop_ratio
        )"""

content = re.sub(
    r'        self.classifier = Classifier2D\(\n            feature_dim, num_classes, drop_ratio\n        \)\n\n        self.has_decoder = has_decoder\n        if self.has_decoder:\n            self.decoder = Localizer\(texture_dim, 1\)',
    m2tr_init_replacement,
    content
)

m2tr_forward_replacement = """    def forward(self, x):
        rgb_input = x["img"]
        B = rgb_input.size(0)

        layers = {}
        rgb = self.model.extract_textures(rgb_input, layers)

        last_freq = None
        for attn, filter, cma in self.layers:
            rgb = attn(rgb)
            freq = filter(rgb)
            last_freq = freq # Storing phase/frequency mapped feature
            rgb = cma(rgb, freq)

        features = self.model.extract_features(rgb, layers)
        
        # Run NPR on original input
        feat_npr = self.npr_branch(rgb_input)
        
        # Fuse branches
        fused_feat = self.fusion_layer(features, last_freq, feat_npr)

        avg_p = F.adaptive_avg_pool2d(fused_feat, (1, 1))
        max_p = F.adaptive_max_pool2d(fused_feat, (1, 1))
        features_flat = (avg_p + max_p).view(B, -1)

        logits = self.classifier(features_flat)

        if self.has_decoder:
            mask = self.decoder(rgb)
            mask = mask.squeeze(-1)

        else:
            mask = None

        output = {"logits": logits, "mask": mask, "features": features_flat}
        return output"""

content = re.sub(
    r'    def forward\(self, x\):.*?return output',
    m2tr_forward_replacement,
    content,
    flags=re.DOTALL
)

with open('M2TR/models/m2tr.py', 'w') as f:
    f.write(content)
