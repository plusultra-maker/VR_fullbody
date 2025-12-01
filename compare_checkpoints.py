import torch
import sys

ckpt_paths = [
    'pretrained_models/vitpose_base_coco_aic_mpii_stripped.pth',
    'pretrained_models/vitpose_base_wholebody_stripped.pth'
]

for ckpt_path in ckpt_paths:
    print(f"\nInspecting {ckpt_path}...")
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu')
        if 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt
        
        has_experts = any('experts' in k for k in state_dict.keys())
        print(f"Has 'experts' keys: {has_experts}")
        
        # Check fc2 shape
        for k, v in state_dict.items():
            if 'blocks.0.mlp.fc2.weight' in k:
                print(f"{k}: {v.shape}")
                break
                
    except Exception as e:
        print(f"Error: {e}")
