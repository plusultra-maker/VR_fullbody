import torch
import copy
import sys

def convert_moe_to_standard(src_path, dst_path):
    print(f"Loading MoE checkpoint from {src_path}...")
    ckpt = torch.load(src_path, map_location='cpu')
    
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt
        
    new_state_dict = copy.deepcopy(state_dict)
    keys_to_remove = []
    
    # Find all blocks with experts
    expert_blocks = set()
    for k in state_dict.keys():
        if 'experts' in k:
            # key format: blocks.0.mlp.experts.0.weight
            block_prefix = k.split('.mlp.experts')[0]
            expert_blocks.add(block_prefix)
            keys_to_remove.append(k)
            
    print(f"Found {len(expert_blocks)} blocks with experts.")
    
    for block_prefix in expert_blocks:
        # Process fc2 weight
        shared_fc2_weight_key = f"{block_prefix}.mlp.fc2.weight"
        shared_fc2_bias_key = f"{block_prefix}.mlp.fc2.bias"
        
        if shared_fc2_weight_key not in state_dict:
            print(f"Warning: {shared_fc2_weight_key} not found, skipping block.")
            continue
            
        shared_weight = state_dict[shared_fc2_weight_key] # [576, 3072]
        shared_bias = state_dict[shared_fc2_bias_key]     # [576]
        
        # Collect experts
        expert_weights = []
        expert_biases = []
        i = 0
        while True:
            w_key = f"{block_prefix}.mlp.experts.{i}.weight"
            b_key = f"{block_prefix}.mlp.experts.{i}.bias"
            if w_key not in state_dict:
                break
            expert_weights.append(state_dict[w_key])
            expert_biases.append(state_dict[b_key])
            i += 1
            
        if not expert_weights:
            print(f"No experts found for {block_prefix}")
            continue
            
        # Average experts
        # Stack: [NumExperts, 192, 3072] -> Mean -> [192, 3072]
        avg_expert_weight = torch.stack(expert_weights).mean(dim=0)
        avg_expert_bias = torch.stack(expert_biases).mean(dim=0)
        
        # Concatenate shared + averaged expert
        # [576, 3072] cat [192, 3072] -> [768, 3072]
        new_weight = torch.cat([shared_weight, avg_expert_weight], dim=0)
        new_bias = torch.cat([shared_bias, avg_expert_bias], dim=0)
        
        # Update state dict
        new_state_dict[shared_fc2_weight_key] = new_weight
        new_state_dict[shared_fc2_bias_key] = new_bias
        
        print(f"Converted {block_prefix}: fc2 {shared_weight.shape} + experts {avg_expert_weight.shape} -> {new_weight.shape}")

    # Remove expert keys
    for k in keys_to_remove:
        if k in new_state_dict:
            del new_state_dict[k]
            
    print(f"Saving converted checkpoint to {dst_path}...")
    torch.save(new_state_dict, dst_path)
    print("Done.")

if __name__ == '__main__':
    src = 'pretrained_models/vitpose_base_wholebody_stripped.pth'
    dst = 'pretrained_models/vitpose_base_wholebody_converted_standard.pth'
    convert_moe_to_standard(src, dst)
