import pickle
import os
import random

def extract_seq_id(img_path):
    # Extract filename from path
    filename = os.path.basename(img_path)
    # Assuming format: {seq_id}_frame_{frame_id}_{view}.png/jpg
    # Split by '_frame_'
    if '_frame_' in filename:
        seq_id = filename.split('_frame_')[0]
        return seq_id
    else:
        # Fallback or error
        print(f"Warning: Could not parse seq_id from {filename}")
        return None

def process_pkl(pkl_path, label):
    print(f"Processing {label} pickle: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    # Check structure
    if isinstance(data, dict) and 'data_list' in data:
        samples = data['data_list']
    elif isinstance(data, list):
        samples = data
    else:
        print(f"Unknown data structure in {pkl_path}")
        return []

    unique_seq_ids = set()
    
    for sample in samples:
        # Try pov_img_path first, then 3rd_img_path, then image_path
        img_path = sample.get('pov_img_path') or sample.get('3rd_img_path') or sample.get('image_path')
        
        if img_path:
            seq_id = extract_seq_id(img_path)
            if seq_id:
                unique_seq_ids.add(seq_id)
    
    print(f"Found {len(unique_seq_ids)} unique sequences in {label}.")
    return list(unique_seq_ids)

def main():
    train_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand_vis_1210/train.pkl'
    val_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand_vis_1210/val.pkl'
    
    train_seqs = process_pkl(train_pkl, 'Train')
    val_seqs = process_pkl(val_pkl, 'Val')
    
    # Select 10 from each
    selected_train = train_seqs[:10]
    selected_val = val_seqs[:10]
    
    output_file = 'selected_seq_ids.txt'
    with open(output_file, 'w') as f:
        f.write("Train Sequences:\n")
        for seq in selected_train:
            f.write(f"{seq}\n")
        
        f.write("\nVal Sequences:\n")
        for seq in selected_val:
            f.write(f"{seq}\n")
            
    print(f"Selected sequences written to {output_file}")
    
    # Print to console as well
    print("\n--- Selected Train Sequences ---")
    for s in selected_train:
        print(s)
        
    print("\n--- Selected Val Sequences ---")
    for s in selected_val:
        print(s)

if __name__ == '__main__':
    main()
