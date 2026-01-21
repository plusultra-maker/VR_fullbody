import os
import cv2
import pickle
import argparse
import numpy as np
from tqdm import tqdm
import re
import csv

# ============================================================================
# Helper Functions from preprocess_bedlam_dual_with_bbox_with_dual_2D.py
# ============================================================================

def smplx_to_unreal_coords(pos_smplx):
    """
    SMPLX (X=Right, Y=Up, Z=Fwd) -> Unreal (X=Right, Y=Fwd, Z=Up)
    Swap Y and Z.
    """
    if pos_smplx.ndim == 1:
        x_unreal = pos_smplx[0]
        y_unreal = pos_smplx[2]  # Z_smplx -> Y_unreal
        z_unreal = pos_smplx[1]  # Y_smplx -> Z_unreal
        return np.array([x_unreal, y_unreal, z_unreal])
    else:
        pos_unreal = pos_smplx.copy()
        pos_unreal[:, 1] = pos_smplx[:, 2]  # Y <- Z
        pos_unreal[:, 2] = pos_smplx[:, 1]  # Z <- Y
        return pos_unreal

def apply_yaw_rotation_lefthand(positions, yaw_degrees):
    """
    Apply Yaw rotation (Left-handed, around Z-axis).
    """
    yaw_rad = np.radians(yaw_degrees)
    
    # Left-hand Z-axis rotation matrix
    R_z_lefthand = np.array([
        [np.cos(yaw_rad),  -np.sin(yaw_rad), 0],
        [np.sin(yaw_rad), np.cos(yaw_rad), 0],
        [0,                0,               1]
    ])
    
    if positions.ndim == 1:
        return R_z_lefthand @ positions
    else:
        return (R_z_lefthand @ positions.T).T

def compute_corrected_values(trans_raw, init_pos, init_yaw):
    """
    Compute the full chain of coordinate transformations.
    Returns dictionary of intermediate and final values.
    """
    # 1. SMPLX -> Unreal (Swap YZ)
    t_unreal = smplx_to_unreal_coords(trans_raw)
    
    # 2. Apply Yaw
    t_rotated = apply_yaw_rotation_lefthand(t_unreal, init_yaw)
    
    # 3. Add Init Pos (World Coords)
    t_world = t_rotated.copy()
    t_world[0] += init_pos[0]
    t_world[1] += init_pos[1]
    
    # 4. Unreal back to SMPLX
    trans_corrected = smplx_to_unreal_coords(t_world)
    
    return {
        'raw_smplx': trans_raw,
        'unreal_base': t_unreal,
        'unreal_rotated': t_rotated,
        'world_pos': t_world,
        'final_smplx': trans_corrected
    }

# ============================================================================
# Projection Logic Added
# ============================================================================

def world_to_camera_coords_3rd(joints_world, camera_pos_3rd=np.array([0.0, 0.0, 1.00])):
    """
    World (Unreal) -> Camera (OpenCV)
    Unreal: X=Right, Y=Fwd, Z=Up (Implied from smplx_to_unreal)
    Mapping: X_cam = Y_unreal, Y_cam = -Z_unreal, Z_cam = X_unreal
    """
    # 1. Translate
    pos_cam_unreal = joints_world - camera_pos_3rd
    
    joints_camera = np.zeros_like(pos_cam_unreal)
    joints_camera[:, 0] = pos_cam_unreal[:, 1]   # X_cam = Y_unreal
    joints_camera[:, 1] = -pos_cam_unreal[:, 2]  # Y_cam = -Z_unreal
    joints_camera[:, 2] = pos_cam_unreal[:, 0]   # Z_cam = X_unreal (Depth)
    
    return joints_camera

def project_camera_to_image_3rd(joints_camera, camera_hfov, image_width=1280, image_height=720):
    sensor_width = 24.0
    hfov_rad = np.radians(camera_hfov)
    focal_length = sensor_width / (2.0 * np.tan(hfov_rad / 2.0))
    sensor_height = sensor_width * image_height / image_width
    
    joints_2d = np.full((joints_camera.shape[0], 2), -1.0, dtype=np.float32)
    
    for i in range(joints_camera.shape[0]):
        x_cam = joints_camera[i, 0]
        y_cam = joints_camera[i, 1]
        z_cam = joints_camera[i, 2]
        
        if z_cam <= 0: continue
        
        x_norm = x_cam / z_cam
        y_norm = y_cam / z_cam
        
        pixel_x = (x_norm * focal_length / sensor_width + 0.5) * image_width
        pixel_y = (y_norm * focal_length / sensor_height + 0.5) * image_height
        
        joints_2d[i, 0] = pixel_x
        joints_2d[i, 1] = pixel_y
        
    return joints_2d

# ============================================================================
# Main Logic
# ============================================================================

def resolve_image_path(base_dir, relative_path):
    path1 = os.path.join(base_dir, relative_path)
    if os.path.exists(path1): return path1
    if 'seq_' in relative_path:
        parts = relative_path.split('seq_', 1)
        if len(parts) > 1:
            suffix = 'seq_' + parts[1]
            path2 = os.path.join(base_dir, suffix)
            if os.path.exists(path2): return path2
    return None

def parse_csv_render_params(csv_path):
    params = {}
    if not os.path.exists(csv_path):
        return params
        
    print(f"Parsing CSV: {csv_path}")
    current_sequence = None
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_type = row.get('Type', '')
            if row_type == 'Group':
                comment = row.get('Comment', '')
                match = re.search(r'sequence_name=([^;]+)', comment)
                if match:
                    raw_seq = match.group(1)
                    if raw_seq.startswith('seq_'):
                        current_sequence = raw_seq.split('seq_')[1]
                    else:
                        current_sequence = raw_seq
                else:
                    current_sequence = None
            elif row_type == 'Body' and current_sequence is not None:
                try:
                    x = float(row.get('X', 0.0)) / 100.0 
                    y = float(row.get('Y', 0.0)) / 100.0
                    yaw = float(row.get('Yaw', 0.0))
                    params[current_sequence] = {'init_pos': (x, y), 'init_yaw': yaw}
                    current_sequence = None
                except ValueError:
                    current_sequence = None
                    pass
    return params

def extract_seq_frame(text):
    match = re.search(r'seq_(\d+)', text)
    seq = match.group(1) if match else None
    
    match_frame = re.search(r'frame_(\d+)', text)
    frame = match_frame.group(1) if match_frame else None
    
    return seq, frame

def parse_eval_list(txt_path):
    targets = []
    print(f"Parsing Eval List: {txt_path}")
    if not os.path.exists(txt_path):
         return targets
         
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            seq, frame = extract_seq_frame(line)
            if seq and frame:
                targets.append({'seq': seq, 'frame': frame, 'source': line})
    return targets

def load_npz_trans(npz_dir, seq_id, image_frame_idx):
    filename = f"seq_{seq_id}.npz"
    path = os.path.join(npz_dir, filename)
    
    if not os.path.exists(path):
        return None, f"File not found: {path}"
        
    try:
        data = np.load(path)
        if 'trans' in data:
            trans_all = data['trans']
            num_frames = trans_all.shape[0]
            gt_frame_idx = int(image_frame_idx) + 1
            
            if gt_frame_idx < num_frames:
                return trans_all[gt_frame_idx], None
            else:
                return None, f"GT Frame {gt_frame_idx} out of bounds (max {num_frames})"
        else:
            return None, f"Key 'trans' not found"
            
    except Exception as e:
        return None, str(e)

def format_vec(v):
    if v is None: return "N/A"
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

def draw_visualization(img, bbox, joints_2d_pkl, pt_root_computed):
    """
    Draw:
    1. BBox (Green)
    2. PKL Joints (Red) - Existing Dataset Logic
    3. Computed Root from Raw Trans (Blue Cross) - New Logic Check
    """
    # 1. BBox
    if bbox is not None:
        x, y, w, h = map(int, bbox[:4])
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    # 2. PKL Joints (Red Dots)
    if joints_2d_pkl is not None:
        joints = np.array(joints_2d_pkl)
        # Ensure it's (N, 2)
        if joints.ndim == 2 and joints.shape[1] == 2:
            for pt in joints:
                if pt[0] > 0 and pt[1] > 0:
                    cv2.circle(img, (int(pt[0]), int(pt[1])), 3, (0, 0, 255), -1)

    # 3. Computed Root (Blue Cross with Yellow Halo)
    if pt_root_computed is not None and pt_root_computed[0] != -1:
        cx, cy = int(pt_root_computed[0]), int(pt_root_computed[1])
        cv2.drawMarker(img, (cx, cy), (255, 0, 0), markerType=cv2.MARKER_CROSS, markerSize=30, thickness=3)
        cv2.circle(img, (cx, cy), 12, (0, 255, 255), 2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--eval_list', required=True)
    parser.add_argument('--pov_img_dir', required=True)
    parser.add_argument('--third_img_dir', required=True)
    parser.add_argument('--smplx_dir', required=True, help="Path to directory containing .npz files")
    parser.add_argument('--output_dir', default='debug_vis_trans')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    csv_params = parse_csv_render_params(args.csv)
    targets = parse_eval_list(args.eval_list)
    
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    
    pkl_map = {}
    for item in data_list:
        s, f_str = extract_seq_frame(item['pov_img_path'])
        if s and f_str:
            pkl_map[(s, f_str)] = item
    
    CAMERA_HFOV = 65.470451 
    
    html_content = ["""
    <html>
    <head>
        <title>Transl Debug Analysis (With PKL Joints)</title>
        <style>
            td {text-align: center; vertical-align: top; padding: 10px; border: 1px solid #ccc; font-family: monospace;} 
            th {background-color: #eee; padding: 10px; border: 1px solid black;}
            img {max-width: 400px;} 
            table {border-collapse: collapse; width: 100%;}
            .val-box { background: #f0f8ff; padding: 5px; border-radius: 4px; text-align: left; margin-bottom: 5px;}
            .calc-box { background: #fff8eb; padding: 5px; border-radius: 4px; text-align: left; font-size: 0.9em; border-left: 3px solid orange;}
            .highlight { color: red; font-weight: bold; }
        </style>
    </head>
    <body>
    <h1>NPZ 'trans' Debug + Projection</h1>
    <ul>
        <li><span style='color:red;'>Red Dots</span>: Joints from PKL (Dataset)</li>
        <li><span style='color:blue;'>Blue Cross</span>: Computed Root from Raw NPZ (New Logic)</li>
        <li>Green Box: BBox from PKL</li>
    </ul>
    """]
    
    for target in tqdm(targets):
        seq = target['seq']
        target_img_idx = int(target['frame'])
        
        params = csv_params.get(seq)
        if not params:
            params = {'init_pos': (0,0), 'init_yaw': 0}
        init_pos = params['init_pos']
        init_yaw = params['init_yaw']
        
        html_content.append(f"<hr><h2>Sequence: {seq}</h2>")
        html_content.append("<table><tr><th>Frame 0</th><th>Target Frame</th></tr>")
        html_content.append("<tr>")
        
        # --- Frame 0 ---
        trans0, err0 = load_npz_trans(args.smplx_dir, seq, 0)
        vals0 = {}
        pt0 = None
        if trans0 is not None:
             vals0 = compute_corrected_values(trans0, init_pos, init_yaw)
             cam_pts = world_to_camera_coords_3rd(vals0['world_pos'][None, :])
             pts_2d = project_camera_to_image_3rd(cam_pts, CAMERA_HFOV)
             pt0 = pts_2d[0]

        item_0 = pkl_map.get((seq, "0000"))
        img_0_html = "Image N/A"
        if item_0:
            path_0 = resolve_image_path(args.third_img_dir, item_0['3rd_img_path'])
            if path_0:
                folder = f"{seq}_debug"
                os.makedirs(os.path.join(args.output_dir, folder), exist_ok=True)
                dest = os.path.join(folder, "frame0_proj.jpg")
                img = cv2.imread(path_0)
                if img is not None:
                    # Draw!
                    draw_visualization(img, item_0.get('bbox_3rd'), item_0.get('joints_2d_3rd'), pt0)
                    cv2.imwrite(os.path.join(args.output_dir, dest), img)
                    img_0_html = f"<img src='{dest}'>"

        # --- Target ---
        trans_t, err_t = load_npz_trans(args.smplx_dir, seq, target_img_idx)
        vals_t = {}
        ptt = None
        if trans_t is not None:
             vals_t = compute_corrected_values(trans_t, init_pos, init_yaw)
             cam_pts = world_to_camera_coords_3rd(vals_t['world_pos'][None, :])
             pts_2d = project_camera_to_image_3rd(cam_pts, CAMERA_HFOV)
             ptt = pts_2d[0]

        item_t = pkl_map.get((seq, target['frame']))
        img_t_html = "Image N/A"
        if item_t:
             path_t = resolve_image_path(args.third_img_dir, item_t['3rd_img_path'])
             if path_t:
                 folder = f"{seq}_debug"
                 os.makedirs(os.path.join(args.output_dir, folder), exist_ok=True)
                 dest = os.path.join(folder, "target_proj.jpg")
                 img = cv2.imread(path_t)
                 if img is not None:
                     draw_visualization(img, item_t.get('bbox_3rd'), item_t.get('joints_2d_3rd'), ptt)
                     cv2.imwrite(os.path.join(args.output_dir, dest), img)
                     img_t_html = f"<img src='{dest}'>"
        
        # --- Output ---
        def make_cell(vals, err):
            if err: return f"<div class='highlight'>{err}</div>"
            return f"""
            <div class='val-box'><b>Raw 'trans':</b><br>{format_vec(vals['raw_smplx'])}</div>
            <div class='calc-box'>
                3. World: <b>{format_vec(vals['world_pos'])}</b>
            </div>
            """
        
        col0 = f"{img_0_html}<br>{make_cell(vals0, err0)}"
        colt = f"{img_t_html}<br>{make_cell(vals_t, err_t)}"
        html_content.append(f"<td>{col0}</td><td>{colt}</td></tr>")
        
        # Drift
        if vals0 and vals_t:
            diff_world = vals_t['world_pos'] - vals0['world_pos']
            html_content.append(f"<tr><td colspan='2'><div class='val-box'><b>World Drift:</b> {format_vec(diff_world)}</div></td></tr>")
        
        html_content.append("</table>")
    
    html_content.append("</body></html>")
    with open(os.path.join(args.output_dir, "index.html"), "w") as f:
        f.write("\n".join(html_content))
    print(f"Done. Report at {args.output_dir}/index.html")

if __name__ == "__main__":
    main()
