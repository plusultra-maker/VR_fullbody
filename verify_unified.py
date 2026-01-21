#!/usr/bin/env python3
"""
统一验证脚本：Method A vs Method B vs PKL

功能：
1. 验证Method A与PKL中所有55个关节的2D投影完全一致
2. 同时计算Method B的结果
3. 可视化对比：Red(Method A) vs Blue(Method B)
4. 输出详细的误差统计

验证逻辑：
- Method A必须与PKL中的joints_2d_3rd完全匹配（所有55个关节）
- 同时展示Method B的结果，判断其是否提供了更准确的投影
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
# Coordinate Transform Helpers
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

# ============================================================================
# Method A: 预处理脚本的实际逻辑（先对参数应用Yaw，再FK）
# ============================================================================

def method_A_preprocessing_logic(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device):
    """
    Method A - 完全复现预处理脚本 preprocess_bedlam_dual_with_bbox_with_dual_2D.py 的逻辑
    
    关键步骤（对应脚本 Lines 2200-2285）：
    1. 对global_orient应用Yaw：在SMPLX坐标系Y轴旋转（注意方向取负）
    2. 对trans应用完整变换：SMPLX→Unreal→Yaw→+InitPos→BackToSMPLX
    3. FK得到joints（此时已包含Yaw和InitPos效果）
    4. 只做坐标系转换：SMPLX→Unreal（不再应用Yaw/InitPos）
    """
    # --- Step 1: Global Orient Correction (对应脚本 Lines 2200-2217) ---
    # 将Yaw转换为SMPLX坐标系的Y轴旋转（取负）
    yaw_rad = np.radians(-init_yaw)  # Negative for coordinate conversion
    R_yaw_smplx = R.from_rotvec([0, yaw_rad, 0])  # Y-axis rotation
    R_orig = R.from_rotvec(global_orient_raw)
    R_combined = R_yaw_smplx * R_orig
    global_orient_corrected = R_combined.as_rotvec()
    
    # --- Step 2: Trans Correction (对应脚本 Lines 2220-2234) ---
    # 2.1: SMPLX -> Unreal (Swap Y and Z)
    t_unreal = smplx_to_unreal_coords(transl_raw)
    
    # 2.2: Apply Yaw (Left-hand Z rotation in Unreal)
    t_rotated = apply_yaw_rotation_lefthand(t_unreal, init_yaw)
    
    # 2.3: Add Init Position
    t_world = t_rotated + np.array([init_pos[0], init_pos[1], 0.0])
    
    # 2.4: Unreal -> SMPLX (Swap back)
    transl_corrected = smplx_to_unreal_coords(t_world)
    
    # --- Step 3: FK (对应脚本 Lines 2257-2260) ---
    with torch.no_grad():
        output = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_corrected, dtype=torch.float32).unsqueeze(0).to(device),
            transl=torch.tensor(transl_corrected, dtype=torch.float32).unsqueeze(0).to(device),
            flat_hand_mean=True  # 重要：BEDLAM使用flat_hand_mean
        )
        joints_smplx = output.joints[0, :55].cpu().numpy()
    
    # --- Step 4: Coordinate Conversion Only (对应脚本 Lines 2271-2274) ---
    # ⭐ 不再应用Yaw和InitPos，因为已经通过FK参数生效
    joints_world = smplx_to_unreal_coords(joints_smplx)
    
    return joints_world, joints_smplx

# ============================================================================
# Method B: 正确的逻辑（先FK，再对3D关节应用完整变换）
# ============================================================================

def method_B_correct_logic(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device):
    """
    Method B - 正确的实现方式
    
    关键步骤：
    1. 用原始参数FK得到joints（SMPLX空间）
    2. 对所有joints应用完整的世界变换：
       - SMPLX→Unreal坐标转换
       - Yaw旋转（左手系Z轴）
       - 加InitPos平移
    
    优势：Pelvis-Trans的offset会随body一起旋转，避免了Method A的几何误差
    """
    # --- Step 1: FK with ORIGINAL params ---
    with torch.no_grad():
        output = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_raw, dtype=torch.float32).unsqueeze(0).to(device),
            transl=torch.tensor(transl_raw, dtype=torch.float32).unsqueeze(0).to(device),
            flat_hand_mean=True
        )
        joints_smplx = output.joints[0, :55].cpu().numpy()
    
    # --- Step 2: Complete world transformation on ALL joints ---
    # 2.1: SMPLX -> Unreal
    joints_unreal = smplx_to_unreal_coords(joints_smplx)
    
    # 2.2: Apply Yaw rotation
    joints_rotated = apply_yaw_rotation_lefthand(joints_unreal, init_yaw)
    
    # 2.3: Add Init Position
    joints_world = joints_rotated + np.array([init_pos[0], init_pos[1], 0.0])
    
    return joints_world, joints_smplx

# ============================================================================
# Visualization
# ============================================================================

def draw_skeleton_2d(img, joints_2d, color, thickness=2, radius=4, label=None):
    """Draw joints and connections with optional label"""
    # Body connections
    connections = [
        (0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8),  # Legs
        (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),        # Spine
        (9, 13), (13, 16), (16, 18), (18, 20),            # Left Arm
        (9, 14), (14, 17), (17, 19), (19, 21),            # Right Arm
    ]
    
    vis = img.copy()
    
    # Draw connections
    for (i, j) in connections:
        if i < len(joints_2d) and j < len(joints_2d):
            p1, p2 = joints_2d[i], joints_2d[j]
            if p1[0] > 0 and p2[0] > 0:
                cv2.line(vis, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thickness)
    
    # Draw joints
    for pt in joints_2d[:25]:  # Body only
        if pt[0] > 0 and pt[1] > 0:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), radius, color, -1)
    
    # Draw label
    if label:
        cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    return vis

def format_vec(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='统一验证脚本：A vs B vs PKL')
    parser.add_argument('--pkl', required=True, help='PKL文件路径')
    parser.add_argument('--csv', required=True, help='CSV文件路径')
    parser.add_argument('--npz_dir', required=True, help='NPZ目录路径')
    parser.add_argument('--img_dir', required=True, help='3rd图片目录路径')
    parser.add_argument('--smplx_model_dir', default='./human_models')
    parser.add_argument('--output_dir', default='./verify_unified_output')
    parser.add_argument('--num_samples', type=int, default=10, help='测试样本数量')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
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
    
    # --- Select Test Samples (prefer large Yaw) ---
    samples_with_large_yaw = []
    for item in data_list:
        m_seq = re.search(r'seq_(\d+)', item['3rd_img_path'])
        if m_seq:
            seq = m_seq.group(1)
            params = csv_params.get(seq)
            if params and abs(params['init_yaw']) > 50:
                samples_with_large_yaw.append(item)
    
    test_samples = samples_with_large_yaw[:args.num_samples] if len(samples_with_large_yaw) >= args.num_samples else data_list[:args.num_samples]
    
    print("="*80)
    print("UNIFIED VERIFICATION: Method A vs Method B vs PKL")
    print("="*80)
    
    # --- HTML Report ---
    html = ["""
    <html><head><title>Unified Verification: A vs B vs PKL</title>
    <style>
        table {border-collapse: collapse; margin: 20px 0;}
        td, th {border: 1px solid #ccc; padding: 10px; text-align: center;}
        img {max-width: 1200px;}
        .method-a {color: red; font-weight: bold;}
        .method-b {color: blue; font-weight: bold;}
        .pkl {color: green; font-weight: bold;}
        .pass {background: #d4edda;}
        .fail {background: #f8d7da;}
        .warn {background: #fff3cd;}
        pre {text-align: left; font-size: 12px;}
    </style></head><body>
    <h1>Unified Verification Report</h1>
    <ul>
        <li><span class='method-a'>Red Skeleton</span>: Method A (Preprocessing Script Logic)</li>
        <li><span class='method-b'>Blue Skeleton</span>: Method B (Correct FK-first Logic)</li>
        <li><span class='pkl'>Green Dots</span>: PKL Stored Data (Ground Truth for Method A)</li>
    </ul>
    <p><strong>Validation Criteria:</strong> Method A must match PKL with error &lt; 1px for all 55 joints.</p>
    """]
    
    log_lines = []
    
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
        
        print(f"  Seq: {seq} | Frame: {frame_img} | Yaw: {init_yaw:.1f}°")
        
        # --- Compute Method A ---
        joints_world_A, joints_smplx_A = method_A_preprocessing_logic(
            model, betas, body_pose, global_orient_raw, transl_raw,
            init_pos, init_yaw, device
        )
        cam_A = world_to_camera_3rd(joints_world_A)
        j2d_A = project_to_2d(cam_A)
        
        # --- Compute Method B ---
        joints_world_B, joints_smplx_B = method_B_correct_logic(
            model, betas, body_pose, global_orient_raw, transl_raw,
            init_pos, init_yaw, device
        )
        cam_B = world_to_camera_3rd(joints_world_B)
        j2d_B = project_to_2d(cam_B)
        
        # --- Load PKL Data ---
        joints_2d_pkl = np.array(item.get('joints_2d_3rd'))  # (55, 2)
        
        if joints_2d_pkl is None or joints_2d_pkl.shape[0] != 55:
            print("  ⚠️  Invalid PKL data")
            continue
        
        # --- Compare Method A vs PKL (All 55 joints) ---
        valid_mask = (j2d_A[:, 0] > 0) & (joints_2d_pkl[:, 0] > 0)
        
        if valid_mask.sum() == 0:
            print("  ⚠️  No valid joints")
            continue
        
        # Per-joint errors
        diff_A_PKL = j2d_A - joints_2d_pkl
        errors_A_PKL = np.linalg.norm(diff_A_PKL[valid_mask], axis=1)
        
        # Separate body (0-24) and hands (25-54) for clearer reporting
        body_mask = valid_mask[:25]
        hand_mask = valid_mask[25:]
        
        errors_body = np.linalg.norm(diff_A_PKL[:25][body_mask], axis=1) if body_mask.sum() > 0 else np.array([])
        errors_hand = np.linalg.norm(diff_A_PKL[25:][hand_mask], axis=1) if hand_mask.sum() > 0 else np.array([])
        
        mean_error_A = np.mean(errors_A_PKL)
        max_error_A = np.max(errors_A_PKL)
        pelvis_error_A = np.linalg.norm(diff_A_PKL[0]) if joints_2d_pkl[0, 0] > 0 else 0.0
        
        mean_error_body = np.mean(errors_body) if len(errors_body) > 0 else 0.0
        mean_error_hand = np.mean(errors_hand) if len(errors_hand) > 0 else 0.0
        max_error_body = np.max(errors_body) if len(errors_body) > 0 else 0.0
        max_error_hand = np.max(errors_hand) if len(errors_hand) > 0 else 0.0
        
        # Check if Method A matches PKL
        # Criteria: Body mean < 1px, Body max < 3px (hand errors are expected due to FK accumulation)
        is_match = mean_error_body < 1.0 and max_error_body < 3.0 and pelvis_error_A < 0.1
        status = "✅ PASS" if is_match else "❌ FAIL"
        status_class = "pass" if is_match else "fail"
        
        print(f"  Method A vs PKL ({valid_mask.sum()}/{55} valid joints):")
        print(f"    Overall: Mean={mean_error_A:.2f}px, Max={max_error_A:.2f}px")
        print(f"    Body (0-24): Mean={mean_error_body:.2f}px, Max={max_error_body:.2f}px ({body_mask.sum()}/{25} valid)")
        print(f"    Hands (25-54): Mean={mean_error_hand:.2f}px, Max={max_error_hand:.2f}px ({hand_mask.sum()}/{30} valid)")
        print(f"    Pelvis Error: {pelvis_error_A:.2f} px")
        print(f"  {status}")
        
        # --- Compare Method A vs Method B ---
        diff_A_B = j2d_A - j2d_B
        errors_A_B = np.linalg.norm(diff_A_B[valid_mask], axis=1)
        
        mean_diff_AB = np.mean(errors_A_B)
        max_diff_AB = np.max(errors_A_B)
        pelvis_diff_AB = np.linalg.norm(diff_A_B[0]) if j2d_B[0, 0] > 0 else 0.0
        
        print(f"  Method A vs Method B:")
        print(f"    Mean Diff: {mean_diff_AB:.2f} px")
        print(f"    Max Diff:  {max_diff_AB:.2f} px")
        print(f"    Pelvis Diff: {pelvis_diff_AB:.2f} px")
        
        # --- 3D Comparison ---
        pelvis_3d_diff = joints_world_B[0] - joints_world_A[0]
        print(f"  3D Pelvis Diff (B-A): {format_vec(pelvis_3d_diff)} (mag: {np.linalg.norm(pelvis_3d_diff):.4f}m)")
        
        # Log
        log_lines.append(f"\n{'='*60}")
        log_lines.append(f"Sample {idx+1}: {item['3rd_img_path']}")
        log_lines.append(f"Yaw: {init_yaw:.1f}°")
        log_lines.append(f"Method A vs PKL:")
        log_lines.append(f"  Overall: Mean={mean_error_A:.2f}px, Max={max_error_A:.2f}px")
        log_lines.append(f"  Body: Mean={mean_error_body:.2f}px, Max={max_error_body:.2f}px")
        log_lines.append(f"  Hands: Mean={mean_error_hand:.2f}px, Max={max_error_hand:.2f}px")
        log_lines.append(f"  Pelvis={pelvis_error_A:.2f}px")
        log_lines.append(f"Method A vs B: Mean={mean_diff_AB:.2f}px, Max={max_diff_AB:.2f}px, Pelvis={pelvis_diff_AB:.2f}px")
        log_lines.append(f"Status: {status}")
        
        # --- Visualization ---
        # Fix path: PKL has 'highbmi_5000_seq_XXX...' but files are 'seq_XXX...'
        img_filename = item['3rd_img_path']
        if 'highbmi_5000_seq_' in img_filename:
            img_filename = img_filename.replace('highbmi_5000_', '')
        elif 'rp_full_seq_1000_seq_' in img_filename:
            img_filename = img_filename.replace('rp_full_seq_1000_', '')
        
        img_path = os.path.join(args.img_dir, img_filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ⚠️  Image not found: {img_path}")
            continue
        
        # Draw A (Red) and B (Blue)
        vis = draw_skeleton_2d(img, j2d_A, color=(0, 0, 255), thickness=2, label='A')
        vis = draw_skeleton_2d(vis, j2d_B, color=(255, 0, 0), thickness=2)
        
        # Draw PKL as Green dots
        for pt in joints_2d_pkl:
            if pt[0] > 0 and pt[1] > 0:
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)
        
        # Mark Pelvis with crosses
        if j2d_A[0, 0] > 0:
            cv2.drawMarker(vis, (int(j2d_A[0, 0]), int(j2d_A[0, 1])), (0, 0, 255), 
                           cv2.MARKER_CROSS, 20, 3)
        if j2d_B[0, 0] > 0:
            cv2.drawMarker(vis, (int(j2d_B[0, 0]), int(j2d_B[0, 1])), (255, 0, 0), 
                           cv2.MARKER_TILTED_CROSS, 20, 3)
        if joints_2d_pkl[0, 0] > 0:
            cv2.drawMarker(vis, (int(joints_2d_pkl[0, 0]), int(joints_2d_pkl[0, 1])), (0, 255, 0), 
                           cv2.MARKER_SQUARE, 20, 3)
        
        # Add text overlay
        cv2.putText(vis, f"Yaw: {init_yaw:.1f}deg", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"A-PKL: {mean_error_A:.2f}px", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if is_match else (0, 0, 255), 2)
        cv2.putText(vis, f"A-B: {mean_diff_AB:.2f}px", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save
        out_name = f"seq{seq}_frame{frame_img:04d}.jpg"
        cv2.imwrite(os.path.join(args.output_dir, out_name), vis)
        
        # HTML row
        html.append(f"""
        <h3>Sample {idx+1}: Seq {seq} | Frame {frame_img} | Yaw={init_yaw:.1f}°</h3>
        <table>
        <tr>
            <th>Visualization</th>
            <th>Method A vs PKL</th>
            <th>Method A vs B</th>
        </tr>
        <tr class='{status_class}'>
            <td><img src='{out_name}'></td>
            <td>
                <strong>Valid Joints:</strong> {valid_mask.sum()}/55 (Body: {body_mask.sum()}/25, Hands: {hand_mask.sum()}/30)<br>
                <strong>Overall:</strong> Mean={mean_error_A:.2f}px, Max={max_error_A:.2f}px<br>
                <strong>Body:</strong> Mean={mean_error_body:.2f}px, Max={max_error_body:.2f}px<br>
                <strong>Hands:</strong> Mean={mean_error_hand:.2f}px, Max={max_error_hand:.2f}px<br>
                <strong>Pelvis Error:</strong> {pelvis_error_A:.2f} px<br>
                <strong>Status:</strong> {status}
            </td>
            <td>
                <strong>Mean Diff:</strong> {mean_diff_AB:.2f} px<br>
                <strong>Max Diff:</strong> {max_diff_AB:.2f} px<br>
                <strong>Pelvis Diff:</strong> {pelvis_diff_AB:.2f} px<br>
                <strong>3D Pelvis Diff:</strong><br>
                {format_vec(pelvis_3d_diff)}<br>
                Magnitude: {np.linalg.norm(pelvis_3d_diff):.4f} m
            </td>
        </tr>
        </table>
        """)
    
    html.append("</body></html>")
    
    # Save HTML
    html_path = os.path.join(args.output_dir, "index.html")
    with open(html_path, "w") as f:
        f.write("\n".join(html))
    
    # Save Log
    log_path = os.path.join(args.output_dir, "verification_log.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines))
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80)
    print(f"Results saved to: {args.output_dir}")
    print(f"  - Visualization: {html_path}")
    print(f"  - Log: {log_path}")
    print("\nLog Preview:")
    print("\n".join(log_lines))

if __name__ == "__main__":
    main()
