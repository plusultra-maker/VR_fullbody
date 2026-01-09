
import os
import pickle
import argparse
import shutil

def main():
    # Source from the backup which is known to be readable in this environment
    source_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_0108/train.pkl.bak'
    # Target is the main file
    target_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_0108/train.pkl'
    
    print(f"Restoring from {source_pkl} and cleaning...")
    
    with open(source_pkl, 'rb') as f:
        data = pickle.load(f)
        
    data_list = data['data_list']
    print(f"Loaded {len(data_list)} samples.")
    
    corrupt_filenames = {
        'rp_full_seq_1000_seq_000018_frame_0106_ego.png',
        'rp_full_seq_1000_seq_000761_frame_0033_ego.png',
        'rp_full_seq_1000_seq_000786_frame_0061_ego.png'
    }
    
    clean_data_list = []
    removed_count = 0
    
    for item in data_list:
        pov_name = os.path.basename(item['pov_img_path'])
        
        if pov_name in corrupt_filenames:
            print(f"Removing corrupt item: {item['pov_img_path']}")
            removed_count += 1
        else:
            clean_data_list.append(item)
            
    print(f"Removed {removed_count} samples.")
    print(f"Remaining: {len(clean_data_list)}")
    
    data['data_list'] = clean_data_list
    
    with open(target_pkl, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved cleaned data to {target_pkl}")

if __name__ == '__main__':
    main()
