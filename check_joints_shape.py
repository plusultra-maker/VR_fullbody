import pickle
import numpy as np

ann_file = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_fixed_dual_2D.pkl'

with open(ann_file, 'rb') as f:
    data = pickle.load(f)

data_list = data['data_list']
print(f"Loaded {len(data_list)} samples")

if len(data_list) > 0:
    sample = data_list[0]
    if 'smplx_body_joints' in sample:
        joints = sample['smplx_body_joints']
        print(f"smplx_body_joints shape: {joints.shape}")
    else:
        print("smplx_body_joints not found in sample")
        
    if 'left_hand_local_joints' in sample:
        print(f"left_hand_local_joints shape: {sample['left_hand_local_joints'].shape}")
        
    if 'right_hand_local_joints' in sample:
        print(f"right_hand_local_joints shape: {sample['right_hand_local_joints'].shape}")
