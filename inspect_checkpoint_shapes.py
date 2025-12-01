import torch
import sys

ckpt_path = 'pretrained_models/vitpose_base_wholebody_stripped.pth'
print(f"Inspecting {ckpt_path}...")
try:
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt
    
    print("Keys and shapes:")
    for k, v in state_dict.items():
        if 'blocks.0.mlp' in k:
            print(f"{k}: {v.shape}")
        if 'pos_embed' in k:
            print(f"{k}: {v.shape}")
            
except Exception as e:
    print(f"Error: {e}")
