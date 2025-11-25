#!/usr/bin/env python3
"""
快速可视化双视角2D关节GT和BBox的调试脚本
不需要加载整个数据集，只处理指定的一帧
"""

import os
import sys
import cv2
import numpy as np
import torch
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import helper functions from the main script
# Assuming the main script is in the same directory
sys.path.append(os.path.dirname(__file__))
from preprocess_bedlam_dual_with_bbox_with_dual_2D import (
    get_head_rotation_matrix,
    compute_ego_camera_extrinsics,
    project_fisheye_ego,
    compute_2d_joints_3rd_view,
    sanitize_bbox,
    parse_csv_render_params,
    convert_yaw_to_global_orient_y,
    smplx_forward,
    extract_mo2cap2_joints,
    load_smplx_model
)

def process_single_frame(
    seq_name, frame_id,
    pov_img_dir, third_img_dir, smplx_dir, smplx_model_dir,
    csv_path, output_dir, device='cuda'
):
    print(f"Processing {seq_name} frame {frame_id}...")
    
    # 1. Load Images
    pov_path = os.path.join(pov_img_dir, f"{seq_name}_frame_{frame_id:04d}_ego.png")
    third_path = os.path.join(third_img_dir, f"{seq_name}_frame_{frame_id:04d}_3rd.png")
    
    if not os.path.exists(pov_path) or not os.path.exists(third_path):
        print(f"❌ Images not found:\n  {pov_path}\n  {third_path}")
        return
        
    ego_img = cv2.imread(pov_path)
    third_img = cv2.imread(third_path)
    
    ego_h, ego_w = ego_img.shape[:2]
    third_h, third_w = third_img.shape[:2]
    
    # 2. Load SMPLX Data for this sequence
    npz_path = os.path.join(smplx_dir, f"{seq_name}.npz")
    if not os.path.exists(npz_path):
        print(f"❌ NPZ not found: {npz_path}")
        return
        
    seq_data = np.load(npz_path)
    
    # Frame Alignment (GT frame = Image frame + 1)
    gt_frame_id = frame_id + 1
    if gt_frame_id >= len(seq_data['poses']):
        print(f"❌ Frame {gt_frame_id} out of range for sequence {seq_name} (len={len(seq_data['poses'])})")
        return

    # 3. Load Render Params from CSV
    # We only parse the CSV once or just grep for the line? 
    # Parsing the whole CSV is fast enough (5000 lines)
    render_params_map = parse_csv_render_params(csv_path)
    seq_key = f"seq_{seq_name}" if not seq_name.startswith('seq_') else seq_name
    
    if seq_key not in render_params_map:
        print(f"❌ Render params not found for {seq_key}")
        return
        
    render_params = render_params_map[seq_key]
    yaw_degrees = render_params['yaw']
    init_position = render_params['init_position']
    camera_hfov = render_params['camera_hfov']
    
    print(f"   Yaw: {yaw_degrees:.2f}, Init Pos: {init_position}, HFOV: {camera_hfov:.2f}")
    
    # 4. Prepare SMPLX Params
    gender = str(seq_data['gender'])
    poses_frame = seq_data['poses'][gt_frame_id].astype(np.float32)
    trans_frame = seq_data['trans'][gt_frame_id].astype(np.float32)
    betas_frame = seq_data['betas'].astype(np.float32)
    global_orient_npz = seq_data['global_ori'][gt_frame_id].astype(np.float32)
    
    # Correct Global Orient
    from scipy.spatial.transform import Rotation as R
    yaw_offset_rad = convert_yaw_to_global_orient_y(yaw_degrees)
    R_original = R.from_rotvec(global_orient_npz)
    R_yaw = R.from_rotvec([0, yaw_offset_rad, 0])
    R_combined = R_yaw * R_original
    global_orient_corrected = R_combined.as_rotvec().astype(np.float32)
    
    smplx_params = {
        'body_pose': torch.tensor(poses_frame[3:66]).unsqueeze(0).to(device),
        'betas': torch.tensor(betas_frame).unsqueeze(0).to(device),
        'global_orient': torch.tensor(global_orient_corrected).unsqueeze(0).to(device),
        'transl': torch.tensor(trans_frame).unsqueeze(0).to(device),
        'jaw_pose': torch.tensor(poses_frame[66:69]).unsqueeze(0).to(device),
        'left_eye_pose': torch.tensor(poses_frame[69:72]).unsqueeze(0).to(device),
        'right_eye_pose': torch.tensor(poses_frame[72:75]).unsqueeze(0).to(device),
        'left_hand_pose': torch.tensor(poses_frame[75:120]).unsqueeze(0).to(device),
        'right_hand_pose': torch.tensor(poses_frame[120:165]).unsqueeze(0).to(device),
    }
    
    # 5. Run SMPLX Forward
    # Load model (cache it if running multiple frames)
    smplx_model = load_smplx_model(smplx_model_dir, gender, device)
    
    with torch.no_grad():
        output = smplx_model(**smplx_params)
        joints_3d = output.joints.cpu().numpy()[0] # (127, 3)
    
    # 6. Compute 3rd View 2D Joints
    joints_3d_global = joints_3d[:55]
    joints_2d_3rd = compute_2d_joints_3rd_view(
        joints_smplx=joints_3d_global,
        init_position=init_position,
        init_yaw=yaw_degrees,
        camera_hfov=camera_hfov,
        image_width=third_w,
        image_height=third_h
    )
    
    # 7. Compute Ego View 2D Joints
    bp = smplx_params['body_pose'].cpu().numpy().reshape(-1)
    go_val = smplx_params['global_orient'].cpu().numpy().reshape(-1)
    
    R_head = get_head_rotation_matrix(bp, global_orient=go_val)
    head_pos = joints_3d[15]
    
    R_w2c, T_w2c = compute_ego_camera_extrinsics(head_pos.reshape(1, 3), R_head.reshape(1, 3, 3))
    R_w2c = R_w2c[0]
    T_w2c = T_w2c[0]
    
    joints_cam = np.dot(joints_3d_global, R_w2c.T) + T_w2c
    joints_2d_ego = project_fisheye_ego(joints_cam, img_w=ego_w, img_h=ego_h)
    
    # 8. Compute Hand BBoxes
    # 3rd View
    l_bbox_3rd = None
    r_bbox_3rd = None
    if joints_2d_3rd is not None:
        l_wrist = joints_2d_3rd[20]
        if l_wrist[0] >= 0:
            l_bbox_3rd = sanitize_bbox(np.array([l_wrist[0]-128, l_wrist[1]-128, 256, 256]), third_w, third_h)
        r_wrist = joints_2d_3rd[21]
        if r_wrist[0] >= 0:
            r_bbox_3rd = sanitize_bbox(np.array([r_wrist[0]-128, r_wrist[1]-128, 256, 256]), third_w, third_h)
            
    # Ego View
    l_bbox_ego = None
    r_bbox_ego = None
    if joints_2d_ego is not None:
        l_wrist = joints_2d_ego[20]
        if l_wrist[0] >= 0:
            l_bbox_ego = sanitize_bbox(np.array([l_wrist[0]-128, l_wrist[1]-128, 256, 256]), ego_w, ego_h)
        r_wrist = joints_2d_ego[21]
        if r_wrist[0] >= 0:
            r_bbox_ego = sanitize_bbox(np.array([r_wrist[0]-128, r_wrist[1]-128, 256, 256]), ego_w, ego_h)
            
    # 9. Visualize
    os.makedirs(output_dir, exist_ok=True)
    
    # 3rd View Vis
    vis_3rd = third_img.copy()
    for jx, jy in joints_2d_3rd:
        if jx >= 0:
            cv2.circle(vis_3rd, (int(jx), int(jy)), 4, (0, 0, 255), -1)
            
    if l_bbox_3rd is not None:
        x, y, w, h = l_bbox_3rd.astype(int)
        cv2.rectangle(vis_3rd, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(vis_3rd, 'L_Hand', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if r_bbox_3rd is not None:
        x, y, w, h = r_bbox_3rd.astype(int)
        cv2.rectangle(vis_3rd, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(vis_3rd, 'R_Hand', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
    cv2.imwrite(os.path.join(output_dir, f"vis_{seq_name}_frame_{frame_id:04d}_3rd.png"), vis_3rd)
    
    # Ego View Vis
    vis_ego = ego_img.copy()
    for jx, jy in joints_2d_ego:
        if jx >= 0:
            cv2.circle(vis_ego, (int(jx), int(jy)), 4, (0, 255, 255), -1)
            
    if l_bbox_ego is not None:
        x, y, w, h = l_bbox_ego.astype(int)
        cv2.rectangle(vis_ego, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(vis_ego, 'L_Hand', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if r_bbox_ego is not None:
        x, y, w, h = r_bbox_ego.astype(int)
        cv2.rectangle(vis_ego, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(vis_ego, 'R_Hand', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
    cv2.imwrite(os.path.join(output_dir, f"vis_{seq_name}_frame_{frame_id:04d}_ego.png"), vis_ego)
    print(f"✅ Saved visualizations to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', type=str, default='seq_000000')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='debug_vis_output')
    args = parser.parse_args()
    
    process_single_frame(
        args.seq, args.frame,
        pov_img_dir='/home/boyang_intern/images/highbmi_5000/highbmi_image_ego',
        third_img_dir='/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd',
        smplx_dir='/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz',
        smplx_model_dir='/home/boyang_intern/VR_fullbody/human_models',
        csv_path='/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv',
        output_dir=args.output_dir
    )
