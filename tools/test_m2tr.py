import torch
from M2TR.models.m2tr import M2TR
mock_cfg = {
    "IMG_SIZE": 320,
    "BACKBONE": "efficientnet-b4",
    "TEXTURE_LAYER": "b2",
    "FEATURE_LAYER": "final",
    "DEPTH": 4,
    "NUM_CLASSES": 2,
    "DROP_RATIO": 0.5,
    "HAS_DECODER": False
}
model = M2TR(mock_cfg)
out = model({'img': torch.randn(8, 3, 320, 320)})
print(out['logits'].shape)
