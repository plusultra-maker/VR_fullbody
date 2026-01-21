import os
import torch
import smplx
import numpy as np
from scipy.spatial.transform import Rotation as R

def format_vec(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

def analyze_offsets():
    # 1. Setup Paths
    smplx_model_dir = "./human_models"
    npz_path = "./verification_samples/seq_000057/seq_000057.npz"
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Load Data
    if not os.path.exists(npz_path):
        print(f"Error: NPZ path not found: {npz_path}")
        return

    data = np.load(npz_path)
    # Check keys
    # print(data.files) 
    
    num_frames = len(data['trans'])
    gender = str(data['gender'])
    print(f"Loaded Sequence: {npz_path}")
    print(f"Gender: {gender}, Frames: {num_frames}")

    # 3. Load Model
    # Fallback logic slightly simplified
    try:
        model = smplx.create(smplx_model_dir, model_type='smplx', gender=gender).to(device)
    except:
        print(f"Warning: Could not load gender '{gender}', falling back to 'female'")
        model = smplx.create(smplx_model_dir, model_type='smplx', gender='female').to(device)

    # =========================================================================
    # EXPERIMENT 1: Consistency Across Frames
    # =========================================================================
    print("\n" + "="*60)
    print("EXPERIMENT 1: Offset Consistency Across Frames (Raw SMPLX Space)")
    print("Offset = Pelvis_Joint - Trans_Parameter")
    print("expected: Should be constant if Pelvis location depends only on shape (betas)")
    print("="*60)

    frames_to_check = [0, 10, 20, 30, 40]
    frames_to_check = [f for f in frames_to_check if f < num_frames]

    # Betas are constant for the sequence usually
    betas = torch.tensor(data['betas'][:10], dtype=torch.float32).unsqueeze(0).to(device)

    for f_idx in frames_to_check:
        # Prepare inputs
        transl_raw = torch.tensor(data['trans'][f_idx], dtype=torch.float32).unsqueeze(0).to(device)
        global_orient_raw = torch.tensor(data['poses'][f_idx, :3], dtype=torch.float32).unsqueeze(0).to(device)
        body_pose_raw = torch.tensor(data['poses'][f_idx, 3:66], dtype=torch.float32).unsqueeze(0).to(device)

        # Run FK
        with torch.no_grad():
            output = model(
                betas=betas,
                global_orient=global_orient_raw,
                body_pose=body_pose_raw,
                transl=transl_raw
            )
            pelvis_pos = output.joints[0, 0].cpu().numpy() # Index 0 is Pelvis
        
        transl_val = transl_raw[0].cpu().numpy()
        offset = pelvis_pos - transl_val
        
        print(f"Frame {f_idx:03d}: Trans={format_vec(transl_val)} | Pelvis={format_vec(pelvis_pos)}")
        print(f"            Offset={format_vec(offset)} (Mag: {np.linalg.norm(offset):.4f})")


    # =========================================================================
    # EXPERIMENT 2: Ablation of Global Rotation (Y-Axis)
    # =========================================================================
    print("\n" + "="*60)
    print("EXPERIMENT 2: Rotation Ablation (Frame 0)")
    print("Modifying global_orient by rotating around SMPLX Y-axis (Up)")
    print("Checking if Offset varies.")
    print("="*60)

    f_idx = 0
    transl_raw = torch.tensor(data['trans'][f_idx], dtype=torch.float32).unsqueeze(0).to(device)
    body_pose_raw = torch.tensor(data['poses'][f_idx, 3:66], dtype=torch.float32).unsqueeze(0).to(device)
    orig_orient_vec = data['poses'][f_idx, :3] # Numpy (3,)

    # Convert original axis-angle to Matrix
    R_orig = R.from_rotvec(orig_orient_vec)
    
    # Define test rotations (degrees around Y)
    test_angles = [0, 45, 90, 180, 270]

    for angle in test_angles:
        # Create rotation matrix for Y-axis rotation
        # "按smplx的Y轴" -> We assume we are rotating the character IN THE WORLD around the vertical axis.
        # R_new = R_y @ R_orig
        R_rot = R.from_euler('y', angle, degrees=True)
        R_new_mat = R_rot.as_matrix() @ R_orig.as_matrix()
        
        # Convert back to axis-angle
        new_orient_vec = R.from_matrix(R_new_mat).as_rotvec()
        
        # Prepare Tensor
        global_orient_input = torch.tensor(new_orient_vec, dtype=torch.float32).unsqueeze(0).to(device)

        # Run FK
        with torch.no_grad():
            output = model(
                betas=betas,
                global_orient=global_orient_input,
                body_pose=body_pose_raw,
                transl=transl_raw
            )
            pelvis_pos = output.joints[0, 0].cpu().numpy()

        transl_val = transl_raw[0].cpu().numpy()
        offset = pelvis_pos - transl_val
        
        print(f"Rot +{angle:<3d} deg (Y): Offset={format_vec(offset)}")
        # Highlight X/Z changes
    
    print("\nConclusion: If Offset changes with rotation, the Pelvis is circling the Trans origin.")

if __name__ == "__main__":
    analyze_offsets()
