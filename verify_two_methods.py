#!/usr/bin/env python3
"""
验证两种计算流程的差异：
方法A (旧/错误): 先对trans/global_orient应用yaw，再FK
方法B (新/正确): 先用原始参数FK，再对3D joints应用坐标变换和yaw

预期：方法B的结果应该与渲染图像对齐，方法A有偏差。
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
# Method A: OLD (Wrong) - Apply Yaw to params BEFORE FK
# ============================================================================

def method_A_old(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device):
    """
    旧逻辑（预处理脚本的实际逻辑）：
    1. 对global_orient: 在SMPLX坐标系应用Yaw (绕Y轴旋转，注意方向)
    2. 对trans: SMPLX->Unreal->Yaw->+InitPos->BackToSMPLX
    3. FK得到joints (已包含Yaw和InitPos效果)
    4. 只做坐标系转换: SMPLX->Unreal (不再应用Yaw)
    """
    # --- Step 1: Transform Global Orient (在SMPLX坐标系中) ---
    # 将Yaw角度转换为弧度，并取负（因为Unreal左手系Z轴 -> SMPLX右手系Y轴）
    yaw_rad = np.radians(-init_yaw)  # Negative for coordinate system conversion
    R_yaw_smplx = R.from_rotvec([0, yaw_rad, 0])  # Y-axis rotation in SMPLX
    R_orig = R.from_rotvec(global_orient_raw)
    R_combined = R_yaw_smplx * R_orig  # Apply Yaw first, then original
    global_orient_corrected = R_combined.as_rotvec()
    
    # --- Step 2: Transform Trans ---
    # 2.1: SMPLX -> Unreal (Swap Y and Z)
    t_unreal = smplx_to_unreal_coords(transl_raw)
    
    # 2.2: Apply Yaw rotation (Left-hand Z-axis in Unreal)
    t_rotated = apply_yaw_rotation_lefthand(t_unreal, init_yaw)
    
    # 2.3: Add Init Position
    t_world = t_rotated + np.array([init_pos[0], init_pos[1], 0.0])
    
    # 2.4: Unreal -> SMPLX (Swap Y and Z back)
    transl_corrected = smplx_to_unreal_coords(t_world)
    
    # --- Step 3: FK with corrected parameters ---
    with torch.no_grad():
        output = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_corrected, dtype=torch.float32).unsqueeze(0).to(device),
            transl=torch.tensor(transl_corrected, dtype=torch.float32).unsqueeze(0).to(device)
        )
        joints_smplx = output.joints[0, :55].cpu().numpy()  # 55 joints
    
    # --- Step 4: Only coordinate system conversion (SMPLX -> Unreal) ---
    # ⭐ 不再应用Yaw和InitPos，因为它们已经通过FK参数生效了
    joints_world = smplx_to_unreal_coords(joints_smplx)
    
    return joints_world

# ============================================================================
# Method B: NEW (Correct) - FK first, then apply transforms to 3D joints
# ============================================================================

def method_B_new(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device):
    """
    新逻辑（正确）：
    1. 用原始参数FK得到joints (SMPLX空间)
    2. 对joints做完整的世界变换:
       - SMPLX->Unreal
       - Yaw旋转 (绕Z轴)
       - 加InitPos平移
    
    这样可以正确处理Pelvis-Trans的offset，因为offset也会被Yaw旋转。
    """
    # --- Step 1: FK with ORIGINAL params ---
    with torch.no_grad():
        output = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_raw, dtype=torch.float32).unsqueeze(0).to(device),
            transl=torch.tensor(transl_raw, dtype=torch.float32).unsqueeze(0).to(device)
        )
        joints_smplx = output.joints[0, :55].cpu().numpy()  # 55 joints
    
    # --- Step 2: Complete world transformation on ALL joints ---
    # 2.1: SMPLX -> Unreal (Swap Y and Z)
    joints_unreal = smplx_to_unreal_coords(joints_smplx)
    
    # 2.2: Apply Yaw rotation (Left-hand Z-axis in Unreal)
    joints_rotated = apply_yaw_rotation_lefthand(joints_unreal, init_yaw)
    
    # 2.3: Add Init Position
    joints_world = joints_rotated + np.array([init_pos[0], init_pos[1], 0.0])
    
    return joints_world

# ============================================================================
# Visualization
# ============================================================================

def draw_skeleton_2d(img, joints_2d, color, thickness=2, radius=4):
    """Draw joints and connections"""
    # Body connections (simplified)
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
    
    return vis

def format_vec(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv')
    parser.add_argument('--npz_dir', default='./verification_samples')
    parser.add_argument('--img_dir', default='./verification_samples')
    parser.add_argument('--smplx_model_dir', default='./human_models')
    parser.add_argument('--output_dir', default='./method_comparison_vis')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # --- Load SMPLX Models ---
    print("Loading SMPLX models...")
    smplx_models = {
        'female': smplx.create(args.smplx_model_dir, model_type='smplx', gender='female').to(device),
        'male': smplx.create(args.smplx_model_dir, model_type='smplx', gender='male').to(device),
    }
    
    # --- Parse CSV ---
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
    
    # --- Test Samples ---
    # Find available sequences
    test_samples = []
    for seq_folder in os.listdir(args.npz_dir):
        if seq_folder.startswith('seq_'):
            seq_id = seq_folder.split('_')[1]
            npz_path = os.path.join(args.npz_dir, seq_folder, f"{seq_folder}.npz")
            img_folder = os.path.join(args.npz_dir, seq_folder, "images_3rd")
            if os.path.exists(npz_path) and os.path.exists(img_folder):
                # Get some frames
                imgs = sorted([f for f in os.listdir(img_folder) if f.endswith('.png')])
                if len(imgs) > 0:
                    # Sample a few frames
                    for img_name in imgs[::max(1, len(imgs)//3)][:3]:
                        m = re.search(r'frame_(\d+)', img_name)
                        if m:
                            test_samples.append({
                                'seq': seq_id,
                                'frame': int(m.group(1)),
                                'npz': npz_path,
                                'img': os.path.join(img_folder, img_name)
                            })
    
    print(f"Found {len(test_samples)} test samples")
    
    # --- HTML Report ---
    html = ["""
    <html><head><title>Method A vs B Comparison</title>
    <style>
        table {border-collapse: collapse; margin: 20px 0;}
        td, th {border: 1px solid #ccc; padding: 10px; text-align: center;}
        img {max-width: 600px;}
        .method-a {color: red;}
        .method-b {color: blue;}
        .diff {background: #fff3cd;}
    </style></head><body>
    <h1>Verification: Method A (Old) vs Method B (New)</h1>
    <ul>
        <li><span class='method-a'>Red Skeleton</span>: Method A (Old - Yaw applied to params before FK)</li>
        <li><span class='method-b'>Blue Skeleton</span>: Method B (New - FK first, then Yaw on 3D joints)</li>
    </ul>
    """]
    
    log_lines = []
    
    for sample in test_samples:
        seq = sample['seq']
        frame_img = sample['frame']
        frame_npz = frame_img + 1  # Image frame 0 -> NPZ frame 1
        
        # Load NPZ
        data = np.load(sample['npz'])
        if frame_npz >= len(data['trans']):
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
        
        # --- Compute with Both Methods ---
        joints_A = method_A_old(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device)
        joints_B = method_B_new(model, betas, body_pose, global_orient_raw, transl_raw, init_pos, init_yaw, device)
        
        # --- Project to 2D ---
        cam_A = world_to_camera_3rd(joints_A)
        cam_B = world_to_camera_3rd(joints_B)
        
        j2d_A = project_to_2d(cam_A)
        j2d_B = project_to_2d(cam_B)
        
        # --- Compute Difference ---
        # Pelvis difference in World coords
        pelvis_diff = joints_B[0] - joints_A[0]
        pelvis_diff_2d = j2d_B[0] - j2d_A[0] if j2d_A[0, 0] > 0 and j2d_B[0, 0] > 0 else np.array([0, 0])
        
        log_lines.append(f"\n{'='*60}")
        log_lines.append(f"Seq: {seq} | Frame: {frame_img} | Yaw: {init_yaw:.1f}°")
        log_lines.append(f"Pelvis 3D Diff (B-A): {format_vec(pelvis_diff)}")
        log_lines.append(f"Pelvis 2D Diff (B-A): [{pelvis_diff_2d[0]:.1f}, {pelvis_diff_2d[1]:.1f}] px")
        
        # --- Visualize ---
        img = cv2.imread(sample['img'])
        if img is None:
            continue
        
        vis = draw_skeleton_2d(img, j2d_A, color=(0, 0, 255), thickness=2)  # Red = A
        vis = draw_skeleton_2d(vis, j2d_B, color=(255, 0, 0), thickness=2)  # Blue = B
        
        # Mark Pelvis
        if j2d_A[0, 0] > 0:
            cv2.drawMarker(vis, (int(j2d_A[0, 0]), int(j2d_A[0, 1])), (0, 0, 255), 
                           cv2.MARKER_CROSS, 20, 3)
        if j2d_B[0, 0] > 0:
            cv2.drawMarker(vis, (int(j2d_B[0, 0]), int(j2d_B[0, 1])), (255, 0, 0), 
                           cv2.MARKER_TILTED_CROSS, 20, 3)
        
        # Save
        out_name = f"seq{seq}_frame{frame_img:04d}.jpg"
        cv2.imwrite(os.path.join(args.output_dir, out_name), vis)
        
        # HTML row
        diff_class = "diff" if np.linalg.norm(pelvis_diff) > 0.01 else ""
        html.append(f"""
        <h3>Seq {seq} | Frame {frame_img} | Yaw={init_yaw:.1f}°</h3>
        <table>
        <tr><th>Image</th><th>3D Pelvis Diff (B-A)</th><th>2D Pelvis Diff (B-A)</th></tr>
        <tr class='{diff_class}'>
            <td><img src='{out_name}'></td>
            <td>{format_vec(pelvis_diff)}<br>Mag: {np.linalg.norm(pelvis_diff):.4f}m</td>
            <td>[{pelvis_diff_2d[0]:.1f}, {pelvis_diff_2d[1]:.1f}] px</td>
        </tr>
        </table>
        """)
    
    html.append("</body></html>")
    
    # Save HTML
    with open(os.path.join(args.output_dir, "index.html"), "w") as f:
        f.write("\n".join(html))
    
    # Save Log
    with open(os.path.join(args.output_dir, "comparison_log.txt"), "w") as f:
        f.write("\n".join(log_lines))
    
    print(f"\nDone! Results at {args.output_dir}/index.html")
    print("\n".join(log_lines[:20]))  # Print first few

if __name__ == "__main__":
    main()
