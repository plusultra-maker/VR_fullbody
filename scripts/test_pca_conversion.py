#!/usr/bin/env python3
"""
Test Script for PCA Conversion

Verifies the conversion from 45-dim Axis-Angle hand pose to 12-dim PCA representation
and back, using SMPLX model components.
"""

import os
import glob
import torch
import numpy as np
import smplx
from scipy.spatial.transform import Rotation as R

# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    'data_root': '/home/boyang_intern/images/gendered_ground_truth',
    'smplx_model_dir': '/home/boyang_intern/VR_fullbody/human_models',
}

# ============================================================================
# Helper Functions
# ============================================================================

def load_smplx_model(model_dir, gender, num_pca_comps=6):
    """Load SMPLX model to get PCA components."""
    try:
        print(f"Loading model from dir: {model_dir}")
        
        # smplx.create expects the root directory containing the 'smplx' folder
        model = smplx.create(model_dir, model_type='smplx', gender=gender, use_pca=True, num_pca_comps=num_pca_comps)
        
        # Determine the actual file path for manual loading if needed
        # Standard path: model_dir/smplx/SMPLX_{GENDER}.npz
        model_path = os.path.join(model_dir, "smplx", f"SMPLX_{gender.upper()}.npz")
        if not os.path.exists(model_path):
             # Fallback check
             model_path = os.path.join(model_dir, f"SMPLX_{gender.upper()}.npz")
             
        return model, model_path
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None, None

def manual_load_components(model_path):
    """Manually load components from npz to verify against model attributes."""
    data = np.load(model_path, allow_pickle=True)
    return {
        'left_comps': data['hands_componentsl'],
        'right_comps': data['hands_componentsr'],
        'left_mean': data['hands_meanl'],
        'right_mean': data['hands_meanr']
    }

def full_to_pca(full_pose, mean, comps, num_comps=6):
    """
    Project 45-dim axis-angle to PCA coefficients.
    full_pose: (B, 45) or (45,)
    mean: (45,)
    comps: (45, 45) - PCA basis
    """
    # Ensure inputs are torch tensors
    if isinstance(full_pose, np.ndarray):
        full_pose = torch.tensor(full_pose, dtype=torch.float32)
    if isinstance(mean, np.ndarray):
        mean = torch.tensor(mean, dtype=torch.float32)
    if isinstance(comps, np.ndarray):
        comps = torch.tensor(comps, dtype=torch.float32)
        
    # Handle batch dim
    if full_pose.dim() == 1:
        full_pose = full_pose.unsqueeze(0)
    
    device = full_pose.device
    mean = mean.to(device)
    comps = comps.to(device)
    
    # Select top components
    # comps shape in npz is usually (45, 45) where rows are components? 
    # Or (num_comps, 45)?
    # Let's check shape at runtime. Assuming (45, 45) from npz.
    # If rows are components, we transpose to project: (B, 45) @ (45, K)
    
    selected_comps = comps[:num_comps] # (K, 45)
    
    delta = full_pose - mean # (B, 45)
    
    # Project: delta @ selected_comps.T -> (B, 45) @ (45, K) -> (B, K)
    pca_coeffs = torch.matmul(delta, selected_comps.t())
    
    return pca_coeffs

def pca_to_full(pca_coeffs, mean, comps):
    """
    Reconstruct 45-dim axis-angle from PCA coefficients.
    pca_coeffs: (B, K)
    mean: (45,)
    comps: (45, 45)
    """
    if isinstance(pca_coeffs, np.ndarray):
        pca_coeffs = torch.tensor(pca_coeffs, dtype=torch.float32)
    if isinstance(mean, np.ndarray):
        mean = torch.tensor(mean, dtype=torch.float32)
    if isinstance(comps, np.ndarray):
        comps = torch.tensor(comps, dtype=torch.float32)
        
    device = pca_coeffs.device
    mean = mean.to(device)
    comps = comps.to(device)
    
    num_comps = pca_coeffs.shape[-1]
    selected_comps = comps[:num_comps] # (K, 45)
    
    # Reconstruct: coeffs @ selected_comps -> (B, K) @ (K, 45) -> (B, 45)
    reconstructed_delta = torch.matmul(pca_coeffs, selected_comps)
    
    full_pose = reconstructed_delta + mean
    
    return full_pose

# ============================================================================
# Main Test
# ============================================================================

def main():
    print("Starting PCA Conversion Test (FK Verification)...")
    
    # 1. Load Data Sample
    npz_files = glob.glob(os.path.join(CONFIG['data_root'], '**', '*.npz'), recursive=True)
    if not npz_files:
        print("No .npz files found. Exiting.")
        return
    
    sample_file = npz_files[0]
    print(f"Using sample file: {sample_file}")
    sample_data = np.load(sample_file)
    
    # Extract params from one frame
    frame_idx = 0
    poses = sample_data['poses'][frame_idx] # (165,)
    betas = sample_data['betas'][:10]
    trans = sample_data['trans'][frame_idx]
    
    # Parse Full Params (AMASS is PCA-based, but we treat it as source of truth)
    # We need to convert AMASS PCA to Full Axis-Angle first to simulate "Our Data"
    # AMASS: 0-3 global, 3-66 body, 66-75 face, 75-120 lhand(45), 120-165 rhand(45)
    
    # Load Model to get components for initial data preparation
    gender = 'male' # Assumption
    model_dir = CONFIG['smplx_model_dir']
    
    # Load Manual Components for Data Prep (Ground Truth Generation)
    # We use these to convert the AMASS PCA data to "Full Axis-Angle" which represents our dataset
    manual_comps_np = manual_load_components(os.path.join(model_dir, "smplx", f"SMPLX_{gender.upper()}.npz"))
    l_comps = manual_comps_np['left_comps']
    l_mean = manual_comps_np['left_mean']
    r_comps = manual_comps_np['right_comps']
    r_mean = manual_comps_np['right_mean']
    
    # Generate "Our Data" (Full Axis-Angle)
    lhand_pca_src = poses[75:120]
    rhand_pca_src = poses[120:165]
    
    lhand_full_gt = np.dot(lhand_pca_src, l_comps) + l_mean
    rhand_full_gt = np.dot(rhand_pca_src, r_comps) + r_mean
    
    print("Generated 'Full Axis-Angle' data from sample (simulating our dataset).")
    
    # 2. Initialize SMPLX Models
    print("\nInitializing SMPLX Models...")
    
    # Model A: Full Rotation (use_pca=False, flat_hand_mean=True)
    # This model expects absolute rotation vectors for hands
    model_full = smplx.create(model_dir, model_type='smplx', gender=gender, 
                              use_pca=False, flat_hand_mean=True, batch_size=1)
    
    # Model B: PCA (use_pca=True, num_pca_comps=12)
    # This model expects PCA coefficients and adds mean internally
    NUM_PCA_COMPS = 12
    model_pca = smplx.create(model_dir, model_type='smplx', gender=gender, 
                             use_pca=True, num_pca_comps=NUM_PCA_COMPS, flat_hand_mean=False, batch_size=1)
    
    # 3. Perform Conversion: Full (45) -> PCA (12)
    print(f"\nConverting Full Pose to {NUM_PCA_COMPS}-dim PCA...")
    
    # Get components from model_pca (ensure consistency)
    # Note: smplx loads components into .hands_components
    # Shape is usually (45, 45)
    if hasattr(model_pca, 'hands_components'):
        # If model has shared components
        model_comps = model_pca.hands_components
        model_mean = model_pca.hands_mean
        l_comps = model_comps
        r_comps = model_comps
        l_mean = model_mean
        r_mean = model_mean
    else:
        # Fallback to manual loading if attribute is missing
        print("Attribute missing, loading manually...")
        manual_comps_np = manual_load_components(os.path.join(model_dir, "smplx", f"SMPLX_{gender.upper()}.npz"))
        
        l_comps = torch.tensor(manual_comps_np['left_comps'], dtype=torch.float32)
        l_mean = torch.tensor(manual_comps_np['left_mean'], dtype=torch.float32)
        r_comps = torch.tensor(manual_comps_np['right_comps'], dtype=torch.float32)
        r_mean = torch.tensor(manual_comps_np['right_mean'], dtype=torch.float32)
    
    # Precompute norms squared for projection
    # Left
    gram_l = torch.matmul(l_comps, l_comps.t())
    norms_sq_l = torch.diag(gram_l)
    
    # Right
    gram_r = torch.matmul(r_comps, r_comps.t())
    norms_sq_r = torch.diag(gram_r)
    
    # Prepare Tensors
    lhand_full_tensor = torch.tensor(lhand_full_gt, dtype=torch.float32).unsqueeze(0) # (1, 45)
    rhand_full_tensor = torch.tensor(rhand_full_gt, dtype=torch.float32).unsqueeze(0) # (1, 45)
    
    # Project Left Hand
    delta_l = lhand_full_tensor - l_mean
    lhand_pca_all = torch.matmul(delta_l, l_comps.t()) / norms_sq_l
    lhand_pca_12 = lhand_pca_all[:, :NUM_PCA_COMPS] # (1, 12)
    
    # Project Right Hand
    delta_r = rhand_full_tensor - r_mean
    rhand_pca_all = torch.matmul(delta_r, r_comps.t()) / norms_sq_r
    rhand_pca_12 = rhand_pca_all[:, :NUM_PCA_COMPS] # (1, 12)
    
    print(f"Converted Left Hand PCA: {lhand_pca_12.shape}")
    print(f"Converted Right Hand PCA: {rhand_pca_12.shape}")
    
    # 4. Run FK and Compare
    print("\nRunning Forward Kinematics...")
    
    # Common Params
    betas_t = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)
    global_orient_t = torch.tensor(poses[0:3], dtype=torch.float32).unsqueeze(0)
    body_pose_t = torch.tensor(poses[3:66], dtype=torch.float32).unsqueeze(0)
    transl_t = torch.tensor(trans, dtype=torch.float32).unsqueeze(0)
    
    # FK A: Full Model
    # Input: Full Axis-Angle Hands
    output_full = model_full(
        betas=betas_t,
        global_orient=global_orient_t,
        body_pose=body_pose_t,
        left_hand_pose=lhand_full_tensor,
        right_hand_pose=rhand_full_tensor,
        transl=transl_t
    )
    joints_full = output_full.joints # (1, 127, 3)
    
    # FK B: PCA Model
    # Input: PCA Coefficients
    output_pca = model_pca(
        betas=betas_t,
        global_orient=global_orient_t,
        body_pose=body_pose_t,
        left_hand_pose=lhand_pca_12,
        right_hand_pose=rhand_pca_12,
        transl=transl_t
    )
    joints_pca = output_pca.joints # (1, 127, 3)
    
    # 5. Analyze Differences
    diff = joints_full - joints_pca
    dist = torch.norm(diff, dim=-1) # (1, 127)
    
    # Indices for hands (approximate for SMPLX)
    # Left Hand: 25-39
    # Right Hand: 40-54
    lhand_idxs = list(range(25, 40))
    rhand_idxs = list(range(40, 55))
    
    lhand_err = dist[0, lhand_idxs].mean().item()
    rhand_err = dist[0, rhand_idxs].mean().item()
    max_err = dist.max().item()
    
    print(f"\n--- Results ---")
    print(f"Left Hand Mean Error (m): {lhand_err:.6f}")
    print(f"Right Hand Mean Error (m): {rhand_err:.6f}")
    print(f"Max Joint Error (m): {max_err:.6f}")
    
    if lhand_err < 0.005 and rhand_err < 0.005:
        print("\n=> SUCCESS: PCA (12-dim) approximation is very close to Full Pose.")
    else:
        print("\n=> WARNING: Significant difference found. Check if 12 dims are sufficient or if projection is correct.")
        
    # 6. Verify "Lossless" Reversibility (Sanity Check)
    # If we use ALL 45 components, error should be ~0
    print("\n--- Sanity Check: 45-dim PCA ---")
    model_pca_45 = smplx.create(model_dir, model_type='smplx', gender=gender, 
                             use_pca=True, num_pca_comps=45, flat_hand_mean=False, batch_size=1)
    
    lhand_pca_45 = lhand_pca_all[:, :45]
    rhand_pca_45 = rhand_pca_all[:, :45]
    
    output_pca_45 = model_pca_45(
        betas=betas_t,
        global_orient=global_orient_t,
        body_pose=body_pose_t,
        left_hand_pose=lhand_pca_45,
        right_hand_pose=rhand_pca_45,
        transl=transl_t
    )
    
    dist_45 = torch.norm(joints_full - output_pca_45.joints, dim=-1)
    print(f"Max Error with 45 comps: {dist_45.max().item():.8f}")
    
    if dist_45.max().item() < 1e-5:
        print("=> Projection logic is mathematically correct (Reversible).")
    else:
        print("=> Projection logic has errors.")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
