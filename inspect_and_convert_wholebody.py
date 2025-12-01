
import torch
import os
from collections import OrderedDict

def inspect_and_convert():
    src_path = 'pretrained_models/vitpose_base_wholebody.pth'
    dst_path = 'pretrained_models/vitpose_base_wholebody_stripped.pth'
    
    print(f"Loading checkpoint from {src_path}...")
    checkpoint = torch.load(src_path, map_location='cpu')
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
        
    print("First 5 keys:")
    for k in list(state_dict.keys())[:5]:
        print(k)
        
    new_state_dict = OrderedDict()
    
    print("Converting keys...")
    for k, v in state_dict.items():
        # Strip 'backbone.' prefix if present
        if k.startswith('backbone.'):
            new_k = k.replace('backbone.', '')
        else:
            new_k = k
            
        # Skip head keys
        if k.startswith('head.') or k.startswith('keypoint_head.'):
            continue
            
        new_state_dict[new_k] = v
        
    print(f"Saving converted checkpoint to {dst_path}...")
    torch.save(new_state_dict, dst_path)
    print("Done!")

if __name__ == '__main__':
    inspect_and_convert()
