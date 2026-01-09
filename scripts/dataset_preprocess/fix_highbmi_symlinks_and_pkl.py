#!/usr/bin/env python3
"""
Script to fix highbmi_5000 dataset symlinks and PKL filenames.
1. Renames image paths in PKL to include 'highbmi_5000_' prefix.
2. Creates symlinks in data/bedlam_dual/images_ego and data/bedlam_dual/images_3rd with the prefixed names.
"""

import os
import pickle
import shutil
from tqdm import tqdm
import argparse

def main():
    # Configuration
    old_pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_dual_2D_visib_1210.pkl'
    new_pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_5000_0105.pkl'
    
    symlink_root = '/home/boyang_intern/VR_fullbody/data/bedlam_dual'
    target_ego_dir = os.path.join(symlink_root, 'images_ego')
    target_3rd_dir = os.path.join(symlink_root, 'images_3rd')
    
    # Source directories (where the actual images are)
    source_ego_dir = '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego'
    source_3rd_dir = '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd'
    
    prefix = 'highbmi_5000_'
    
    print(f"Loading PKL: {old_pkl_path}")
    with open(old_pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
        is_dict_wrapper = True
    else:
        data_list = data
        is_dict_wrapper = False
        
    print(f"Found {len(data_list)} samples.")
    
    # Ensure target directories exist
    os.makedirs(target_ego_dir, exist_ok=True)
    os.makedirs(target_3rd_dir, exist_ok=True)
    
    print(f"Creating symlinks in:\n  {target_ego_dir}\n  {target_3rd_dir}")
    
    modified_count = 0
    
    for item in tqdm(data_list, desc="Processing"):
        # Get current filenames (assuming they are just filenames like seq_...png)
        # If they are paths, we take basename
        old_pov_name = os.path.basename(item['pov_img_path'])
        old_3rd_name = os.path.basename(item['3rd_img_path'])
        
        # Check if already prefixed (safety check)
        if old_pov_name.startswith(prefix):
            new_pov_name = old_pov_name
        else:
            new_pov_name = f"{prefix}{old_pov_name}"
            
        if old_3rd_name.startswith(prefix):
            new_3rd_name = old_3rd_name
        else:
            new_3rd_name = f"{prefix}{old_3rd_name}"
            
        # Update PKL item
        item['pov_img_path'] = new_pov_name
        item['3rd_img_path'] = new_3rd_name
        
        # Create Symlinks
        # POV
        src_pov = os.path.join(source_ego_dir, old_pov_name)
        dst_pov = os.path.join(target_ego_dir, new_pov_name)
        
        if not os.path.exists(dst_pov):
            if os.path.exists(src_pov):
                os.symlink(src_pov, dst_pov)
            else:
                print(f"Warning: Source POV image not found: {src_pov}")
        
        # 3rd
        src_3rd = os.path.join(source_3rd_dir, old_3rd_name)
        dst_3rd = os.path.join(target_3rd_dir, new_3rd_name)
        
        if not os.path.exists(dst_3rd):
            if os.path.exists(src_3rd):
                os.symlink(src_3rd, dst_3rd)
            else:
                print(f"Warning: Source 3rd image not found: {src_3rd}")
                
        modified_count += 1

    # Save new PKL
    print(f"Saving new PKL to: {new_pkl_path}")
    if is_dict_wrapper:
        data['data_list'] = data_list
        output_data = data
    else:
        output_data = data_list
        
    with open(new_pkl_path, 'wb') as f:
        pickle.dump(output_data, f)
        
    print("Done!")

if __name__ == '__main__':
    main()
