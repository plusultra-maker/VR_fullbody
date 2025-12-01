
import torch

def inspect_shapes():
    path = 'pretrained_models/vitpose_base_wholebody.pth'
    print(f"Loading {path}...")
    state_dict = torch.load(path, map_location='cpu')
    
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
        
    keys_to_check = [
        'backbone.blocks.0.mlp.fc1.weight',
        'backbone.blocks.0.mlp.fc2.weight',
        'backbone.pos_embed',
        'backbone.patch_embed.proj.weight'
    ]
    
    for k in keys_to_check:
        if k in state_dict:
            print(f"{k}: {state_dict[k].shape}")
        else:
            print(f"{k}: NOT FOUND")

if __name__ == '__main__':
    inspect_shapes()
