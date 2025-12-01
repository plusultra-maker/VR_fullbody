
import torch
import os
from collections import OrderedDict

def convert_checkpoint():
    src_path = 'pretrained_models/vitformer_base_joint_converted.pth'
    dst_path = 'pretrained_models/vitformer_base_joint_converted_v2.pth'
    
    print(f"Loading checkpoint from {src_path}...")
    checkpoint = torch.load(src_path, map_location='cpu')
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
        
    new_state_dict = OrderedDict()
    
    print("Converting keys...")
    for k, v in state_dict.items():
        new_k = k
        
        # Fix FFN -> MLP mapping
        # blocks.X.ffn.blocks.0.0 -> blocks.X.mlp.fc1
        if 'ffn.blocks.0.0' in k:
            new_k = k.replace('ffn.blocks.0.0', 'mlp.fc1')
        # blocks.X.ffn.blocks.1 -> blocks.X.mlp.fc2
        elif 'ffn.blocks.1' in k:
            new_k = k.replace('ffn.blocks.1', 'mlp.fc2')
            
        # ln1 -> last_norm
        if 'ln1.' in k:
            new_k = k.replace('ln1.', 'last_norm.')

            
        # Remove cls_token if present (since model doesn't use it)
        if 'cls_token' in k:
            print(f"Skipping {k}")
            continue
            
        # Remove head keys if present (we only want backbone)
        if k.startswith('head.') or k.startswith('keypoint_head.') or 'pose_3d_head' in k:
            # print(f"Skipping head key: {k}")
            continue
            
        new_state_dict[new_k] = v
        
    print(f"Saving converted checkpoint to {dst_path}...")
    torch.save(new_state_dict, dst_path)
    print("Done!")

if __name__ == '__main__':
    convert_checkpoint()
