import pickle
import numpy as np
import os
import sys

def verify_gt_content():
    # Paths
    gt_npz_path = '/home/boyang_intern/VR_fullbody/visualizations/rp_seq_predictions/motion_npz_train_set/rp_full_seq_1000_seq_000001_gt.npz'
    ann_pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_0105/rp_full_seq_1000_train.pkl'
    
    print(f"Checking GT NPZ: {gt_npz_path}")
    
    if not os.path.exists(gt_npz_path):
        print(f"Error: NPZ file not found at {gt_npz_path}")
        return

    # 1. Load the generated NPZ
    try:
        npz_data = np.load(gt_npz_path)
        print("NPZ keys:", list(npz_data.keys()))
        
        # Extract first frame data from NPZ
        # Assuming 'poses' contains [global_orient, body_pose, ...]
        # SMPL-X: global_orient (3), body_pose (63), jaw_pose (3), leye_pose (3), reye_pose (3), left_hand_pose (45), right_hand_pose (45)
        # Total 165? Or maybe it's just root_orient + pose_body?
        
        npz_poses = npz_data['poses']
        npz_trans = npz_data['trans']
        print(f"NPZ poses shape: {npz_poses.shape}")
        print(f"NPZ trans shape: {npz_trans.shape}")
        
        # Get the first frame's global orient (first 3 values)
        npz_frame0_root = npz_poses[0, :3]
        npz_frame0_body = npz_poses[0, 3:66] # Next 63
        
        print(f"NPZ Frame 0 Root Orient: {npz_frame0_root}")
        
    except Exception as e:
        print(f"Error loading NPZ: {e}")
        return

    # 2. Load the Annotation PKL to find the ground truth
    print(f"Loading annotations from {ann_pkl_path}...")
    with open(ann_pkl_path, 'rb') as f:
        ann_data = pickle.load(f)
        
    if isinstance(ann_data, dict) and 'data_list' in ann_data:
        ann_list = ann_data['data_list']
    else:
        ann_list = ann_data
        
    # Find the corresponding frame in annotations
    # We are looking for seq_000001, frame 0.
    # The filename pattern is likely rp_full_seq_1000_seq_000001_frame_0000_pov.png or similar.
    
    target_seq = "seq_000001"
    target_frame_idx = 0 # Assuming 0-based index in NPZ corresponds to frame 0
    
    found_ann = None
    for item in ann_list:
        img_path = item['pov_img_path']
        if target_seq in img_path and f"frame_{target_frame_idx:04d}" in img_path:
            found_ann = item
            print(f"Found matching annotation: {os.path.basename(img_path)}")
            break
            
    if found_ann:
        smplx_params = found_ann['smplx_params']
        ann_global_orient = smplx_params['global_orient']
        ann_body_pose = smplx_params['body_pose']
        
        print(f"Annotation Global Orient: {ann_global_orient}")
        
        # Compare
        # Note: NPZ might be flattened. Annotation might be (1, 3) or (3,).
        ann_root_flat = np.array(ann_global_orient).flatten()
        npz_root_flat = np.array(npz_frame0_root).flatten()
        
        diff = np.linalg.norm(ann_root_flat - npz_root_flat)
        print(f"Difference in Root Orient: {diff}")
        
        if diff < 1e-4:
            print("SUCCESS: NPZ matches Annotation PKL!")
        else:
            print("FAILURE: NPZ does NOT match Annotation PKL.")
            print(f"NPZ: {npz_root_flat}")
            print(f"Ann: {ann_root_flat}")
            
    else:
        print("Could not find matching annotation in PKL.")

if __name__ == "__main__":
    verify_gt_content()
