import re

with open('configs/m2tr_aug.yaml', 'r') as f:
    content = f.read()

# Replace COMPRESSION ranges
content = re.sub(r'COMPRESSION_LOW: \d+', 'COMPRESSION_LOW: 70', content)
content = re.sub(r'COMPRESSION_HIGH: \d+', 'COMPRESSION_HIGH: 100', content)
content = re.sub(r'COMPRESSION_PARAMS: \[\d+, \d+\]', 'COMPRESSION_PARAMS: [70, 100]', content)

# Add Downscale
content = re.sub(
    r'ISONoise,\n\s*Blur\n\s*\]',
    'ISONoise,\n          Blur,\n          Downscale\n        ]',
    content
)

# Add DOWNSCALE_PARAMS
content = re.sub(
    r'COARSE_DROPOUT_PARAMS: \[10, 10, 10\]',
    'COARSE_DROPOUT_PARAMS: [10, 10, 10]\n    DOWNSCALE_PARAMS: [0.25, 0.5]',
    content
)

with open('configs/m2tr_aug.yaml', 'w') as f:
    f.write(content)
