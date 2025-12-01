import torch
import os

def inspect_checkpoint(ckpt_path):
    print(f"Inspecting: {ckpt_path}")
    if not os.path.exists(ckpt_path):
        print("File not found.")
        return

    try:
        ckpt = torch.load(ckpt_path, map_location='cpu')
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    if isinstance(ckpt, dict):
        print(f"Keys in checkpoint: {ckpt.keys()}")
        if 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
            print("Found 'state_dict'.")
        elif 'model' in ckpt:
            state_dict = ckpt['model']
            print("Found 'model'.")
        else:
            state_dict = ckpt
            print("Assuming dictionary is state_dict.")
        
        # Print first few keys to understand structure
        print("\nFirst 20 keys in state_dict:")
        for i, key in enumerate(state_dict.keys()):
            if i >= 20: break
            print(f"  {key}: {state_dict[key].shape}")
            
    else:
        print("Checkpoint is not a dictionary.")

print("--- Inspecting New Hand Checkpoint ---")
inspect_checkpoint('/home/boyang_intern/VR_fullbody/pretrained_models/vitformer_base_joint_best_metric.pt')

print("\n--- Inspecting Existing ViTPose Checkpoint (if available) ---")
inspect_checkpoint('/home/boyang_intern/VR_fullbody/pretrained_models/vitpose_base_coco_aic_mpii.pth')
