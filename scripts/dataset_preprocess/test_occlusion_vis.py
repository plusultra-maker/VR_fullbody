import os
import sys
import cv2
import torch
import numpy as np
import glob
import random
from tqdm import tqdm
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# Add current directory to path to import the script
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Import functions from the main script
from preprocess_bedlam_dual_with_bbox_with_dual_2D import (
    load_smplx_model,
    smplx_forward,
    compute_2d_joints_3rd_view,
    project_fisheye_ego,
    compute_hand_visibility,
    compute_hand_bbox_dynamic,
    get_head_rotation_matrix,
    compute_ego_camera_extrinsics,
    parse_csv_render_params,
    parse_yaw_from_csv,
    convert_yaw_to_global_orient_y,
    axis_angle_to_6d,
    convert_body_pose_to_6d
)

def main():
    # Paths (Hardcoded for verification based on run_bedlam_dual_preprocess_with_hand_bbox.sh)
    pov_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
    third_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd"
    smplx_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz"
    smplx_model_dir = "/home/boyang_intern/VR_fullbody/human_models"
    csv_path = "/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv"
    output_vis_dir = "vis_occlusion_check_v2"
    
    os.makedirs(output_vis_dir, exist_ok=True)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. Load SMPLX Models
    print("Loading SMPLX models...")
    smplx_models = {
        'male': load_smplx_model(smplx_model_dir, 'male', device),
        'female': load_smplx_model(smplx_model_dir, 'female', device),
        # 'neutral': load_smplx_model(smplx_model_dir, 'neutral', device) # Missing in this env
    }
    
    # 2. Load CSV Params
    print("Loading CSV params...")
    render_params = parse_csv_render_params(csv_path)
    yaw_map = parse_yaw_from_csv(csv_path)
    
    # 3. Scan for images
    print("Scanning images...")
    # Get all pngs in 3rd view
    all_3rd_imgs = glob.glob(os.path.join(third_img_dir, "*.png"))
    if not all_3rd_imgs:
        print("No images found!")
        return

    # Sample random images
    num_samples = 20
    sampled_paths = random.sample(all_3rd_imgs, min(num_samples, len(all_3rd_imgs)))
    
    print(f"Processing {len(sampled_paths)} samples...")
    
    for img_path_3rd in tqdm(sampled_paths):
        basename = os.path.basename(img_path_3rd)
        # Format: seq_000000_frame_0002_3rd.png
        parts = basename.split('_')
        seq_name = f"{parts[0]}_{parts[1]}" # seq_000000
        frame_str = parts[3] # 0002
        frame_idx = int(frame_str)
        
        # Construct POV path
        pov_basename = basename.replace('3rd', 'ego')
        img_path_pov = os.path.join(pov_img_dir, pov_basename)
        
        if not os.path.exists(img_path_pov):
            print(f"POV image not found: {img_path_pov}")
            continue
            
        # Load NPZ
        npz_path = os.path.join(smplx_dir, f"{seq_name}.npz")
        if not os.path.exists(npz_path):
            print(f"NPZ not found: {npz_path}")
            continue
            
        try:
            data = np.load(npz_path)
            # Frame alignment fix: GT frame = Image frame + 1
            gt_frame_idx = frame_idx + 1
            
            if gt_frame_idx >= len(data['poses']):
                print(f"Frame {gt_frame_idx} out of bounds for {seq_name}")
                continue
                
            # Extract params
            gender = str(data['gender'])
            poses = data['poses'][gt_frame_idx]
            trans = data['trans'][gt_frame_idx]
            betas = data['betas']
            global_ori = data['global_ori'][gt_frame_idx]
            
            # Correct Global Orient with Yaw
            if seq_name in yaw_map:
                yaw_deg = yaw_map[seq_name]
                yaw_rad = convert_yaw_to_global_orient_y(yaw_deg)
                
                R_orig = R.from_rotvec(global_ori)
                R_yaw = R.from_rotvec([0, yaw_rad, 0])
                R_combined = R_yaw * R_orig
                global_orient_corrected = R_combined.as_rotvec().astype(np.float32)
            else:
                global_orient_corrected = global_ori
                R_yaw = None
            
            smplx_params = {
                'body_pose': poses[3:66].astype(np.float32),
                'betas': betas.astype(np.float32),
                'global_orient': global_orient_corrected.astype(np.float32),
                'transl': trans.astype(np.float32),
                'jaw_pose': poses[66:69].astype(np.float32),
                'left_eye_pose': poses[69:72].astype(np.float32),
                'right_eye_pose': poses[72:75].astype(np.float32),
                'left_hand_pose': poses[75:120].astype(np.float32),
                'right_hand_pose': poses[120:165].astype(np.float32)
            }
            
            # Run SMPLX
            smplx_model = smplx_models[gender]
            joints_3d, vertices = smplx_forward(smplx_model, smplx_params, device)
            
            # --- 3rd View 2D ---
            joints_2d_3rd = None
            if seq_name in render_params:
                rp = render_params[seq_name]
                
                # Un-rotate for 3rd view projection (as per script logic)
                if R_yaw is not None:
                    transl_val = smplx_params['transl']
                    joints_3d_global = joints_3d[:55]
                    joints_local = joints_3d_global - transl_val
                    joints_unrotated = R_yaw.inv().apply(joints_local) + transl_val
                else:
                    joints_unrotated = joints_3d[:55]
                
                joints_2d_3rd = compute_2d_joints_3rd_view(
                    joints_unrotated,
                    rp['init_position'],
                    rp['yaw'],
                    rp['camera_hfov'],
                    1280, 720
                )
            
            # --- Ego View 2D ---
            joints_2d_ego = None
            # Get Ego Extrinsics
            bp = smplx_params['body_pose']
            go = smplx_params['global_orient']
            R_head = get_head_rotation_matrix(bp, global_orient=go)
            head_pos = joints_3d[15]
            R_w2c, T_w2c = compute_ego_camera_extrinsics(head_pos.reshape(1,3), R_head.reshape(1,3,3))
            R_w2c = R_w2c[0]
            T_w2c = T_w2c[0]
            
            # Project
            joints_3d_subset = joints_3d[:55]
            joints_cam = np.dot(joints_3d_subset, R_w2c.T) + T_w2c
            
            # Get image size
            img_pov = cv2.imread(img_path_pov)
            ego_h, ego_w = img_pov.shape[:2]
            joints_2d_ego = project_fisheye_ego(joints_cam, img_w=ego_w, img_h=ego_h)
            
            # --- Visibility Check ---
            hand_vis_3rd, hand_vis_ego, mask_3rd, mask_ego = compute_hand_visibility(
                vertices=vertices,
                joints_3d=joints_3d,
                init_position=rp['init_position'] if seq_name in render_params else None,
                init_yaw=rp['yaw'] if seq_name in render_params else None,
                camera_hfov=rp['camera_hfov'] if seq_name in render_params else None,
                R_yaw_inv=R_yaw.inv() if R_yaw else None,
                transl=smplx_params['transl'],
                R_w2c_ego=R_w2c,
                T_w2c_ego=T_w2c,
                ego_img_w=ego_w,
                ego_img_h=ego_h
            )
            
            # --- Visualization ---
            
            # 1. 3rd View
            img_3rd = cv2.imread(img_path_3rd)
            if joints_2d_3rd is not None:
                # Draw Joints
                # Left Hand: 25-39, Wrist 20
                # Right Hand: 40-54, Wrist 21
                
                # Draw Left Hand
                for j_idx in [20] + list(range(25, 40)):
                    pt = joints_2d_3rd[j_idx]
                    if pt[0] != -1:
                        is_vis = mask_3rd['left'].get(j_idx, False)
                        color = (0, 255, 0) if is_vis else (0, 0, 255) # Green=Vis, Red=Occ
                        cv2.circle(img_3rd, (int(pt[0]), int(pt[1])), 3, color, -1)
                
                # Draw Right Hand
                for j_idx in [21] + list(range(40, 55)):
                    pt = joints_2d_3rd[j_idx]
                    if pt[0] != -1:
                        is_vis = mask_3rd['right'].get(j_idx, False)
                        color = (0, 255, 0) if is_vis else (0, 0, 255)
                        cv2.circle(img_3rd, (int(pt[0]), int(pt[1])), 3, color, -1)
                        
                # Draw BBoxes
                lh_bbox = compute_hand_bbox_dynamic(joints_2d_3rd[20], joints_2d_3rd[25:40], 1280, 720)
                rh_bbox = compute_hand_bbox_dynamic(joints_2d_3rd[21], joints_2d_3rd[40:55], 1280, 720)
                
                if lh_bbox is not None:
                    x,y,w,h = map(int, lh_bbox)
                    cv2.rectangle(img_3rd, (x,y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(img_3rd, f"L Vis: {hand_vis_3rd['left']:.2f}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                if rh_bbox is not None:
                    x,y,w,h = map(int, rh_bbox)
                    cv2.rectangle(img_3rd, (x,y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(img_3rd, f"R Vis: {hand_vis_3rd['right']:.2f}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.imwrite(os.path.join(output_vis_dir, f"{basename}_3rd_vis.jpg"), img_3rd)
            
            # 2. Ego View
            if joints_2d_ego is not None:
                # Draw Left Hand
                for j_idx in [20] + list(range(25, 40)):
                    pt = joints_2d_ego[j_idx]
                    if pt[0] != -1:
                        is_vis = mask_ego['left'].get(j_idx, False)
                        color = (0, 255, 0) if is_vis else (0, 0, 255)
                        cv2.circle(img_pov, (int(pt[0]), int(pt[1])), 3, color, -1)
                
                # Draw Right Hand
                for j_idx in [21] + list(range(40, 55)):
                    pt = joints_2d_ego[j_idx]
                    if pt[0] != -1:
                        is_vis = mask_ego['right'].get(j_idx, False)
                        color = (0, 255, 0) if is_vis else (0, 0, 255)
                        cv2.circle(img_pov, (int(pt[0]), int(pt[1])), 3, color, -1)
                        
                # Draw BBoxes
                lh_bbox = compute_hand_bbox_dynamic(joints_2d_ego[20], joints_2d_ego[25:40], ego_w, ego_h)
                rh_bbox = compute_hand_bbox_dynamic(joints_2d_ego[21], joints_2d_ego[40:55], ego_w, ego_h)
                
                if lh_bbox is not None:
                    x,y,w,h = map(int, lh_bbox)
                    cv2.rectangle(img_pov, (x,y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(img_pov, f"L Vis: {hand_vis_ego['left']:.2f}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                if rh_bbox is not None:
                    x,y,w,h = map(int, rh_bbox)
                    cv2.rectangle(img_pov, (x,y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(img_pov, f"R Vis: {hand_vis_ego['right']:.2f}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.imwrite(os.path.join(output_vis_dir, f"{basename}_ego_vis.jpg"), img_pov)
            
        except Exception as e:
            print(f"Error processing {basename}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
