import pickle
import os
from pathlib import Path

def remove_corrupt_samples(pkl_path, corrupt_filenames):
    if not os.path.exists(pkl_path):
        print(f"Skipping non-existent file: {pkl_path}")
        return

    print(f"Processing {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data_dict = pickle.load(f)

    data = data_dict['data_list']
    original_len = len(data)
    
    filtered_data = []
    removed_count = 0
    
    for item in data:
        pov_name = Path(item['pov_img_path']).name
        # The key is '3rd_img_path' in the PKL
        third_name = Path(item['3rd_img_path']).name
        
        if pov_name in corrupt_filenames or third_name in corrupt_filenames:
            removed_count += 1
            continue
        filtered_data.append(item)

    if removed_count > 0:
        data_dict['data_list'] = filtered_data
        with open(pkl_path, 'wb') as f:
            pickle.dump(data_dict, f)
        print(f"  Removed {removed_count} samples. New size: {len(filtered_data)}")
    else:
        print(f"  No corrupt samples found in this file.")

if __name__ == "__main__":
    corrupt_files = [
        "rp_full_seq_1000_seq_000018_frame_0106_ego.png",
        "rp_full_seq_1000_seq_000000_frame_0093_ego.png"
    ]
    
    base_dir = "/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_0105"
    pkls = ["train.pkl", "val.pkl", "train_debug.pkl"]
    
    for pkl in pkls:
        remove_corrupt_samples(os.path.join(base_dir, pkl), corrupt_files)
