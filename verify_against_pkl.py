#!/usr/bin/env python3
"""
验证方法A是否与PKL中存储的数据一致
如果一致，说明方法A正确复现了预处理脚本的逻辑
"""

import os
import torch
import smplx
import numpy as np
import cv2
import pickle
import csv
import re
from scipy.spatial.transform import Rotation as R

# ============================================================================
# Coordinate Transform Helpers (与verify_two_methods.py相同)
# ============================================================================

def smplx_to_unreal_coords(pos_smplx):
    """SMPLX(Y-up) -> Unreal(Z-up): swap Y and Z"""
    if pos_smplx.ndim == 1:
        return np.array([pos_smplx[0], pos_smplx[2], pos_smplx[1]])
    else:
        pos_unreal = pos_smplx.copy()
        pos_unreal[:, 1] = pos_smplx[:, 2]
        pos_unreal[:, 2] = pos_smplx[:, 1]
        return pos_unreal

def apply_yaw_rotation_lefthand(positions, yaw_degrees):
    """Left-hand Z rotation (Unreal convention)"""
    yaw_rad = np.radians(yaw_degrees)
    R_z = np.array([
        [np.cos(yaw_rad), -np.sin(yaw_rad), 0],
        [np.sin(yaw_rad),  np.cos(yaw_rad), 0],
        [0,                0,               1]
    ])
    if positions.ndim == 1:
        return R_z @ positions
    return (R_z @ positions.T).T

def world_to_camera_3rd(joints_world, camera_pos=np.array([0.0, 0.0, 1.00])):
    """Unreal World -> Camera (OpenCV convention)"""
    pos_rel = joints_world - camera_pos
    joints_cam = np.zeros_like(pos_rel)
    joints_cam[:, 0] = pos_rel[:, 1]    # X_cam = Y_unreal (Right)
    joints_cam[:, 1] = -pos_rel[:, 2]   # Y_cam = -Z_unreal (Down)
    joints_cam[:, 2] = pos_rel[:, 0]    # Z_cam = X_unreal (Depth)
    return joints_cam

def project_to_2d(joints_cam, hfov=65.470451, img_w=1280, img_h=720):
    """Pinhole projection"""
    sensor_w = 24.0
    focal = sensor_w / (2.0 * np.tan(np.radians(hfov) / 2.0))
    sensor_h = sensor_w * img_h / img_w
    
    joints_2d = np.full((len(joints_cam), 2), -1.0, dtype=np.float32)
    for i, (x, y, z) in enumerate(joints_cam):
        if z > 0.01:
            u = (x / z * focal / sensor_w + 0.5) * img_w
            v = (y / z * focal / sensor_h + 0.5) * img_h
            joints_2d[i] = [u, v]
    return joints_2d

def method_A_recompute(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device):
    """
    方法A：复现预处理脚本逻辑
    """
    # --- Step 1: Transform Global Orient ---
    yaw_rad = np.radians(-init_yaw)
    R_yaw_smplx = R.from_rotvec([0, yaw_rad, 0])
    R_orig = R.from_rotvec(global_orient_raw)
    R_combined = R_yaw_smplx * R_orig
    global_orient_corrected = R_combined.as_rotvec()
    
    # --- Step 2: Transform Trans ---
    t_unreal = smplx_to_unreal_coords(transl_raw)
    t_rotated = apply_yaw_rotation_lefthand(t_unreal, init_yaw)
    t_world = t_rotated + np.array([init_pos[0], init_pos[1], 0.0])
    transl_corrected = smplx_to_unreal_coords(t_world)
    
    # --- Step 3: FK ---
    with torch.no_grad():
        output = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_corrected, dtype=torch.float32).unsqueeze(0).to(device),
            transl=torch.tensor(transl_corrected, dtype=torch.float32).unsqueeze(0).to(device),
            flat_hand_mean=True
        )
        joints_smplx = output.joints[0, :55].cpu().numpy()
    
    # --- Step 4: Coordinate conversion only ---
    joints_world = smplx_to_unreal_coords(joints_smplx)
    
    return joints_world, joints_smplx

def format_vec(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True, help='PKL file path')
    parser.add_argument('--csv', required=True, help='CSV file path')
    parser.add_argument('--npz_dir', required=True, help='NPZ directory')
    parser.add_argument('--img_dir', required=True, help='3rd image directory')
    parser.add_argument('--smplx_model_dir', default='./human_models')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of samples to check')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # --- Load PKL ---
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        pkl_data = pickle.load(f)
    data_list = pkl_data['data_list']
    print(f"Total samples in PKL: {len(data_list)}\n")
    
    # --- Load SMPLX Models ---
    print("Loading SMPLX models...")
    smplx_models = {
        'female': smplx.create(args.smplx_model_dir, model_type='smplx', gender='female', flat_hand_mean=True).to(device),
        'male': smplx.create(args.smplx_model_dir, model_type='smplx', gender='male', flat_hand_mean=True).to(device),
    }
    
    # --- Parse CSV ---
    print("Parsing CSV...")
    csv_params = {}
    with open(args.csv, 'r') as f:
        reader = csv.DictReader(f)
        current_seq = None
        for row in reader:
            if row['Type'] == 'Group':
                m = re.search(r'sequence_name=([^;]+)', row['Comment'])
                if m:
                    s = m.group(1)
                    if s.startswith('seq_'): s = s.split('seq_')[1]
                    current_seq = s
            elif row['Type'] == 'Body' and current_seq:
                try:
                    csv_params[current_seq] = {
                        'init_pos': np.array([float(row['X'])/100, float(row['Y'])/100, 0.0]),
                        'init_yaw': float(row['Yaw'])
                    }
                except: pass
                current_seq = None
    
    print(f"CSV params loaded: {len(csv_params)} sequences\n")
    
    # --- Sample and Compare ---
    print("="*80)
    print("COMPARING METHOD A (Recomputed) vs PKL (Stored)")
    print("="*80)
    
    # Select samples with large Yaw
    samples_with_yaw = []
    for item in data_list:
        m_seq = re.search(r'seq_(\d+)', item['3rd_img_path'])
        if m_seq:
            seq = m_seq.group(1)
            params = csv_params.get(seq)
            if params and abs(params['init_yaw']) > 50:  # Large Yaw
                samples_with_yaw.append(item)
    
    # Take first few
    test_samples = samples_with_yaw[:args.num_samples] if len(samples_with_yaw) >= args.num_samples else data_list[:args.num_samples]
    
    for idx, item in enumerate(test_samples):
        print(f"\n{'='*60}")
        print(f"Sample {idx+1}/{len(test_samples)}: {item['3rd_img_path']}")
        
        # Extract seq and frame
        m_seq = re.search(r'seq_(\d+)', item['3rd_img_path'])
        m_frame = re.search(r'frame_(\d+)', item['3rd_img_path'])
        if not m_seq or not m_frame:
            print("  ⚠️  Cannot parse seq/frame")
            continue
        
        seq = m_seq.group(1)
        frame_img = int(m_frame.group(1))
        frame_npz = frame_img + 1
        
        # Load NPZ
        npz_path = os.path.join(args.npz_dir, f"seq_{seq}.npz")
        if not os.path.exists(npz_path):
            print(f"  ⚠️  NPZ not found: {npz_path}")
            continue
        
        data = np.load(npz_path)
        if frame_npz >= len(data['trans']):
            print(f"  ⚠️  Frame {frame_npz} out of bounds")
            continue
        
        gender = str(data['gender'])
        if gender not in smplx_models:
            gender = 'female'
        model = smplx_models[gender]
        
        # Get params
        transl_raw = data['trans'][frame_npz]
        global_orient_raw = data['poses'][frame_npz, :3]
        body_pose = torch.tensor(data['poses'][frame_npz, 3:66], dtype=torch.float32).unsqueeze(0).to(device)
        betas = torch.tensor(data['betas'][:10], dtype=torch.float32).unsqueeze(0).to(device)
        
        # CSV params
        params = csv_params.get(seq, {'init_pos': np.zeros(3), 'init_yaw': 0.0})
        init_pos = params['init_pos']
        init_yaw = params['init_yaw']
        
        print(f"  Yaw: {init_yaw:.1f}°")
        
        # --- Recompute with Method A ---
        joints_world_A, joints_smplx_A = method_A_recompute(
            model, betas, body_pose, global_orient_raw, transl_raw, 
            init_pos, init_yaw, device
        )
        
        # Project to 2D
        cam_A = world_to_camera_3rd(joints_world_A)
        j2d_A = project_to_2d(cam_A)
        
        # --- Load from PKL ---
        joints_2d_pkl = item.get('joints_2d_3rd')  # (55, 2)
        wholebody_pkl = item.get('wholebody_local_joints')  # (55, 3) - local to pelvis
        
        if joints_2d_pkl is None:
            print("  ⚠️  No joints_2d_3rd in PKL")
            continue
        
        # --- Compare 2D ---
        joints_2d_pkl = np.array(joints_2d_pkl)
        
        # Filter valid joints (both have valid projections)
        valid_mask = (j2d_A[:, 0] > 0) & (joints_2d_pkl[:, 0] > 0)
        
        if valid_mask.sum() == 0:
            print("  ⚠️  No valid joints for comparison")
            continue
        
        diff_2d = j2d_A[valid_mask] - joints_2d_pkl[valid_mask]
        mean_diff = np.mean(np.linalg.norm(diff_2d, axis=1))
        max_diff = np.max(np.linalg.norm(diff_2d, axis=1))
        
        # Compare Pelvis specifically
        pelvis_diff_2d = j2d_A[0] - joints_2d_pkl[0] if joints_2d_pkl[0, 0] > 0 else np.array([0, 0])
        
        print(f"  2D Comparison ({valid_mask.sum()} valid joints):")
        print(f"    Mean Error: {mean_diff:.2f} px")
        print(f"    Max Error:  {max_diff:.2f} px")
        print(f"    Pelvis Error: [{pelvis_diff_2d[0]:.2f}, {pelvis_diff_2d[1]:.2f}] px")
        
        # --- Visual Check ---
        if mean_diff > 1.0:
            print(f"  ⚠️  WARNING: Large discrepancy detected!")
            print(f"    Method A Pelvis 2D: [{j2d_A[0, 0]:.1f}, {j2d_A[0, 1]:.1f}]")
            print(f"    PKL Pelvis 2D:      [{joints_2d_pkl[0, 0]:.1f}, {joints_2d_pkl[0, 1]:.1f}]")
        else:
            print(f"  ✅ Method A matches PKL (within 1px tolerance)")
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
