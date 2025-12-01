import torch
import os
from collections import OrderedDict

def convert_checkpoint(src_path, dst_path):
    print(f"Converting {src_path} -> {dst_path}")
    ckpt = torch.load(src_path, map_location='cpu')
    
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt
        
    new_state_dict = OrderedDict()
    
    for k, v in state_dict.items():
        new_k = k
        
        # 1. Strip 'backbone.' prefix if present (we want to load into the backbone module directly)
        if new_k.startswith('backbone.'):
            new_k = new_k.replace('backbone.', '')
            
        # 2. Map specific keys for the new hand checkpoint
        # patch_embed.projection -> patch_embed.proj
        new_k = new_k.replace('patch_embed.projection.', 'patch_embed.proj.')
        
        # layers -> blocks
        new_k = new_k.replace('layers.', 'blocks.')
        
        # ln1 -> norm1
        new_k = new_k.replace('.ln1.', '.norm1.')
        
        # ln2 -> norm2
        new_k = new_k.replace('.ln2.', '.norm2.')
        
        # ffn.layers.0.0 -> mlp.fc1
        new_k = new_k.replace('.ffn.layers.0.0.', '.mlp.fc1.')
        
        # ffn.layers.1 -> mlp.fc2
        new_k = new_k.replace('.ffn.layers.1.', '.mlp.fc2.')
        
        print(f"  {k} -> {new_k}")
        new_state_dict[new_k] = v
        
    # Save
    torch.save(new_state_dict, dst_path)
    print("Done.")

if __name__ == '__main__':
    src = '/home/boyang_intern/VR_fullbody/pretrained_models/vitformer_base_joint_best_metric.pt'
    dst = '/home/boyang_intern/VR_fullbody/pretrained_models/vitformer_base_joint_converted.pth'
    convert_checkpoint(src, dst)
