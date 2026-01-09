import os
import pickle
import shutil
import sys

def extract_seq_id(img_path):
    filename = os.path.basename(img_path)
    if '_frame_' in filename:
        seq_id = filename.split('_frame_')[0]
        return seq_id
    return None

def load_targets(txt_path):
    train_targets = set()
    val_targets = set()
    current_set = None
    
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "Train Sequences:" in line:
                current_set = train_targets
                continue
            if "Val Sequences:" in line:
                current_set = val_targets
                continue
            
            if current_set is not None:
                current_set.add(line)
                
    return train_targets, val_targets

def collect_images(pkl_path, targets, output_dir, pov_prefix, third_prefix):
    print(f"Scanning {pkl_path} for {len(targets)} targets...")
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    if isinstance(data, dict) and 'data_list' in data:
        samples = data['data_list']
    else:
        samples = data
        
    found_targets = set()
    
    for sample in samples:
        # Get paths (relative)
        pov_rel = sample.get('pov_img_path')
        third_rel = sample.get('3rd_img_path')
        
        if not pov_rel or not third_rel:
            continue
            
        seq_id = extract_seq_id(pov_rel)
        
        if seq_id in targets and seq_id not in found_targets:
            # Found a match!
            found_targets.add(seq_id)
            
            # Construct full paths
            pov_full = os.path.join(pov_prefix, pov_rel)
            third_full = os.path.join(third_prefix, third_rel)
            
            # Copy files
            if os.path.exists(pov_full):
                dst_pov = os.path.join(output_dir, f"{seq_id}_ego.png")
                shutil.copy(pov_full, dst_pov)
            else:
                print(f"Warning: POV image not found: {pov_full}")
                
            if os.path.exists(third_full):
                dst_third = os.path.join(output_dir, f"{seq_id}_3rd.png")
                shutil.copy(third_full, dst_third)
            else:
                print(f"Warning: 3rd image not found: {third_full}")
                
            print(f"Collected {seq_id}")
            
            if len(found_targets) == len(targets):
                break
                
    remaining = targets - found_targets
    if remaining:
        print(f"Warning: Could not find images for: {remaining}")

def main():
    # Config
    txt_path = 'selected_seq_ids.txt'
    output_dir = 'sample_images_collection'
    
    train_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand_vis_1210/train.pkl'
    val_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand_vis_1210/val.pkl'
    
    pov_prefix = '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego'
    third_prefix = '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd'
    
    # Setup
    os.makedirs(output_dir, exist_ok=True)
    train_targets, val_targets = load_targets(txt_path)
    
    print(f"Targets loaded: {len(train_targets)} Train, {len(val_targets)} Val")
    
    # Process
    collect_images(train_pkl, train_targets, output_dir, pov_prefix, third_prefix)
    collect_images(val_pkl, val_targets, output_dir, pov_prefix, third_prefix)
    
    print(f"\nCollection complete. Images saved to {output_dir}/")
    
    # Print IDs again as requested
    print("\n--- Collected Sequence IDs ---")
    with open(txt_path, 'r') as f:
        print(f.read())

if __name__ == "__main__":
    main()
