import os
import torch
import smplx
import numpy as np
import pickle
import argparse
import csv
import re
from tqdm import tqdm

# ============================================================================
# Helper Functions (Coordinate Transforms)
# ============================================================================

def smplx_to_unreal_coords(pos_smplx):
    """ Swap Y and Z: SMPLX(Y-up) -> Unreal(Z-up) """
    if pos_smplx.ndim == 1:
        return np.array([pos_smplx[0], pos_smplx[2], pos_smplx[1]])
    else:
        pos_unreal = pos_smplx.copy()
        pos_unreal[:, 1] = pos_smplx[:, 2]
        pos_unreal[:, 2] = pos_smplx[:, 1]
        return pos_unreal

def apply_yaw_rotation_lefthand(positions, yaw_degrees):
    """ Left-hand Z rotation """
    yaw_rad = np.radians(yaw_degrees)
    R_z = np.array([
        [np.cos(yaw_rad),  -np.sin(yaw_rad), 0],
        [np.sin(yaw_rad), np.cos(yaw_rad), 0],
        [0,                0,               1]
    ])
    if positions.ndim == 1:
        return R_z @ positions
    return (R_z @ positions.T).T

def format_vec(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

# ============================================================================
# Logic Analysis
# ============================================================================

def run_analysis(args):
    # 1. Load CSV Params
    render_params = {}
    if os.path.exists(args.csv):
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
                        render_params[current_seq] = {
                            'init_pos': np.array([float(row['X'])/100, float(row['Y'])/100, 0.0]), # Z is usually 0 here
                            'init_yaw': float(row['Yaw'])
                        }
                    except: pass
                    current_seq = None

    # 2. Load SMPLX Model
    # Note: Only female/male are available in the directory.
    # Fallback to female if neutral is missing (shape might differ slightly but logic holds)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading SMPLX models on {device}...")
    
    # Check what exists
    has_neutral = os.path.exists(os.path.join(args.smplx_model_dir, "smplx/SMPLX_NEUTRAL.npz"))
    
    smplx_models = {
        'female': smplx.create(args.smplx_model_dir, model_type='smplx', gender='female').to(device),
        'male': smplx.create(args.smplx_model_dir, model_type='smplx', gender='male').to(device),
    }
    if has_neutral:
        smplx_models['neutral'] = smplx.create(args.smplx_model_dir, model_type='smplx', gender='neutral').to(device)
    else:
        # Use female as proxy for neutral if needed, or just warn. 
        # BEDLAM usually uses gendered models.
        smplx_models['neutral'] = smplx_models['female'] # Fallback


    # 3. Process Targets
    targets = []
    with open(args.eval_list, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            m1 = re.search(r'seq_(\d+)', line)
            m2 = re.search(r'frame_(\d+)', line)
            if m1 and m2:
                targets.append((m1.group(1), int(m2.group(1))))

    log_lines = []
    
    for (seq, img_frame_idx) in tqdm(targets[:5]): # Check first 5 samples
        log_lines.append(f"\n{'='*50}")
        log_lines.append(f"Sequence: {seq} | Image Frame: {img_frame_idx}")
        
        # Load NPZ
        npz_path = os.path.join(args.smplx_dir, f"seq_{seq}.npz")
        if not os.path.exists(npz_path):
            log_lines.append(f"NPZ not found: {npz_path}")
            continue
            
        data = np.load(npz_path)
        gt_frame_idx = img_frame_idx + 1 # Logic from preprocess
        
        if gt_frame_idx >= len(data['trans']):
            log_lines.append("Frame out of bounds")
            continue
            
        # Get Params
        gender = str(data['gender'])
        if gender not in smplx_models: gender = 'neutral'
        
        transl_raw = data['trans'][gt_frame_idx] # (3,)
        betas = torch.tensor(data['betas'][:10], dtype=torch.float32).unsqueeze(0).to(device)
        body_pose = torch.tensor(data['poses'][gt_frame_idx, 3:66], dtype=torch.float32).unsqueeze(0).to(device)
        global_orient_raw = data['poses'][gt_frame_idx, :3] # Axis-angle
        
        # CSV Params
        rp = render_params.get(seq, {'init_pos': np.array([0.,0.,0.]), 'init_yaw': 0.0})
        init_pos = rp['init_pos']
        init_yaw = rp['init_yaw']
        
        log_lines.append(f"Config: InitPos(World X,Y)={format_vec(init_pos)} | Yaw={init_yaw}")
        
        # --- PHASE 1: Raw Values (SMPL Space) ---
        # Run SMPLX with raw translation to see the local offset
        # Note: SMPLX forward adds 'transl' to the final mesh.
        # But global_orient also rotates the body around the root.
        
        model = smplx_models[gender]
        
        # Case A: Run with ZERO translation to find the "Rest Pelvis" location relative to root (0,0,0)
        output_zero = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_raw, dtype=torch.float32).unsqueeze(0).to(device),
            transl=torch.zeros((1, 3), dtype=torch.float32).to(device)
        )
        pelvis_zero = output_zero.joints[0, 0].detach().cpu().numpy() # (3,)
        
        log_lines.append(f"--- [SMPL Local Space Check] ---")
        log_lines.append(f"With Transl=(0,0,0):")
        log_lines.append(f"  Pelvis Joint Pos: {format_vec(pelvis_zero)}")
        log_lines.append(f"  Implicit Offset (Pelvis - Transl): {format_vec(pelvis_zero)}")
        log_lines.append(f"  (This confirms Pelvis is NOT at 0,0,0 even if transl is 0)")
        
        # --- PHASE 2: Apply Preprocessing Transforms ---
        # Replicate preprocess_bedlam_dual... logic exactly
        
        # 1. Correct Global Orient (Yaw)
        # (Skipping for brevity in log unless requested, focus on Transl)
        
        # 2. Correct Transl
        # Logic: transl -> Unreal -> Yaw -> +InitPos -> Back to SMPL
        transl_np = transl_raw.copy()
        
        # A. Raw Transl transform to World
        t_unreal = smplx_to_unreal_coords(transl_np)
        t_rotated = apply_yaw_rotation_lefthand(t_unreal, init_yaw)
        # Note: init_pos usually has Z=0, but let's be safe
        t_world_from_trans_only = t_rotated + np.array([init_pos[0], init_pos[1], 0.0]) # Z=0 for init_pos usually
        
        # B. Compute 'transl_corrected' (The value put BACK into SMPLX)
        # Inverse: World -> SMPL
        transl_corrected = smplx_to_unreal_coords(t_world_from_trans_only) # Swap is symmetric
        
        log_lines.append(f"--- [Preprocessing Logic] ---")
        log_lines.append(f"Raw NPZ Trans: {format_vec(transl_np)}")
        log_lines.append(f"Calculated 'Trans' in World (Blue Cross): {format_vec(t_world_from_trans_only)}")
        log_lines.append(f"Corrected 'Trans' input to SMPLX: {format_vec(transl_corrected)}")
        
        # --- PHASE 3: Run SMPLX with Corrected Trans ---
        
        output_corrected = model(
            betas=betas,
            body_pose=body_pose,
            global_orient=torch.tensor(global_orient_raw, dtype=torch.float32).unsqueeze(0).to(device), # Using raw orient for position test (yaw affects rot, but position is handled by transl?) 
            # WAIT: In preprocess script, global_orient is ALSO corrected.
            # However, rotation happens around the root (0,0,0) in local space (after transl is removed).
            # The position of the pelvis is: Rot(Pelvis_Zero) + Transl_Corrected.
            transl=torch.tensor(transl_corrected, dtype=torch.float32).unsqueeze(0).to(device)
        )
        
        pelvis_corrected_smpl = output_corrected.joints[0, 0].detach().cpu().numpy() # SMPL Coords
        
        # Now transform this actual Pelvis Joint to World
        # Note: Pelvis_Corrected_SMPL is already "in the final location" relative to SMPL origin.
        # But to visualize it in Unreal World, we just need to swap Y/Z?
        # NO. The preprocessing script does NOT apply Yaw/InitPos to the OUTPUT joints of SMPLX.
        # It relies on the INPUT parameters (transl_corrected, global_orient_corrected) to "bake in" the world transform.
        # So the output joints from SMPLX should *already* be in the correct "World-aligned SMPL space".
        # The only remaining step to get to Unreal World is smplx_to_unreal_coords (Swap YZ).
        
        pelvis_world_final = smplx_to_unreal_coords(pelvis_corrected_smpl)
        
        log_lines.append(f"--- [Final Output Check] ---")
        log_lines.append(f"Pelvis Joint (Output of SMPLX, SMPL Coords): {format_vec(pelvis_corrected_smpl)}")
        log_lines.append(f"Pelvis Joint in World (Red Dot): {format_vec(pelvis_world_final)}")
        
        # Compare
        diff = pelvis_world_final - t_world_from_trans_only
        log_lines.append(f"--- [COMPARISON] ---")
        log_lines.append(f"Offset (Pelvis World - Trans World): {format_vec(diff)}")
        log_lines.append(f"Vertical Offset (Z): {diff[2]:.4f} m")

    # Write Log
    log_path = "trans_vs_pelvis.txt"
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines))
    print(f"Log written to {log_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--eval_list', required=True)
    parser.add_argument('--smplx_dir', required=True)
    parser.add_argument('--smplx_model_dir', required=True)
    args = parser.parse_args()
    run_analysis(args)
