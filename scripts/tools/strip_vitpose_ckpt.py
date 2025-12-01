import torch
import os
from collections import OrderedDict

def strip_backbone_prefix(src_path, dst_path):
    print(f"Stripping 'backbone.' prefix from {src_path} -> {dst_path}")
    if not os.path.exists(src_path):
        print("Source file not found.")
        return

    ckpt = torch.load(src_path, map_location='cpu')
    
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt
        
    new_state_dict = OrderedDict()
    
    for k, v in state_dict.items():
        if k.startswith('backbone.'):
            new_k = k.replace('backbone.', '')
            new_state_dict[new_k] = v
        else:
            new_state_dict[k] = v
            
    # Save
    torch.save(new_state_dict, dst_path)
    print("Done.")

if __name__ == '__main__':
    src = '/home/boyang_intern/VR_fullbody/pretrained_models/vitpose_base_coco_aic_mpii.pth'
    dst = '/home/boyang_intern/VR_fullbody/pretrained_models/vitpose_base_coco_aic_mpii_stripped.pth'
    strip_backbone_prefix(src, dst)
