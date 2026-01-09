#!/usr/bin/env python3
"""
Extract RP Full Seq subset from merged train/val PKLs.
"""

import os
import pickle
import argparse
from pathlib import Path

def extract_subset(input_pkl, output_pkl, prefix="rp_full_seq_1000"):
    print(f"Processing {input_pkl}...")
    if not os.path.exists(input_pkl):
        print(f"  Error: File not found: {input_pkl}")
        return

    with open(input_pkl, 'rb') as f:
        data_dict = pickle.load(f)
    
    # Handle both list and dict wrapper
    if isinstance(data_dict, dict) and 'data_list' in data_dict:
        data_list = data_dict['data_list']
        is_dict = True
    else:
        data_list = data_dict
        is_dict = False

    print(f"  Original size: {len(data_list)}")
    
    filtered_list = []
    for item in data_list:
        # Check pov_img_path
        # The path in PKL might be a full path or just a filename depending on how it was saved.
        # Based on previous checks, it seems to be just the filename in the merged PKL, 
        # or a relative path. We check the filename part.
        pov_path = item.get('pov_img_path', '')
        pov_name = Path(pov_path).name
        
        if pov_name.startswith(prefix):
            filtered_list.append(item)
            
    print(f"  Extracted size: {len(filtered_list)}")
    
    if is_dict:
        output_data = {'data_list': filtered_list}
    else:
        output_data = filtered_list
        
    print(f"  Saving to {output_pkl}...")
    with open(output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    print("  Done.")

def main():
    parser = argparse.ArgumentParser(description="Extract subset from PKL based on filename prefix")
    parser.add_argument('--data_dir', type=str, 
                        default='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_0105',
                        help='Directory containing train.pkl and val.pkl')
    parser.add_argument('--prefix', type=str, default='rp_full_seq_1000',
                        help='Prefix to filter by')
    
    args = parser.parse_args()
    
    # Process train
    train_in = os.path.join(args.data_dir, 'train.pkl')
    train_out = os.path.join(args.data_dir, f'{args.prefix}_train.pkl')
    extract_subset(train_in, train_out, args.prefix)
    
    # Process val
    val_in = os.path.join(args.data_dir, 'val.pkl')
    val_out = os.path.join(args.data_dir, f'{args.prefix}_val.pkl')
    extract_subset(val_in, val_out, args.prefix)

if __name__ == "__main__":
    main()
