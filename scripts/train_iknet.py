#!/usr/bin/env python3
"""
IKNet Pre-training Script

Trains an Inverse Kinematics Network (IKNet) to predict SMPLX rotation parameters (6D)
from 3D joint positions and shape parameters.

Architecture:
- 3 Independent MLPs: Body, Left Hand, Right Hand
- Input: Shape (10) + Joint Positions (Body: 29*3, Hands: 16*3)
- Output: 6D Rotation Parameters (Body: 1+21 joints, Hands: 15 joints)

Data Source:
- AMASS/SMPLX .npz files in /home/boyang_intern/images/gendered_ground_truth
"""

import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import smplx
from tqdm import tqdm
import pickle
from scipy.spatial.transform import Rotation as R

# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    'data_root': '/home/boyang_intern/images/gendered_ground_truth',
    'smplx_model_dir': '/home/boyang_intern/VR_fullbody/human_models',
    'batch_size': 64,
    'num_workers': 0,
    'lr': 1e-4,
    'epochs': 10,
    'save_dir': 'checkpoints/iknet_pretrain',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'hidden_dim': 512,
    'num_layers': 3,
    # Input Joint Counts (matches updated preprocess logic)
    'num_body_joints': 29,
    'num_hand_joints': 16,
}

# ============================================================================
# Helper Functions (Copied/Adapted from preprocess script)
# ============================================================================

def rotation_matrix_to_6d(rotation_matrix):
    """Convert 3x3 rotation matrix to 6D representation (first 2 columns)."""
    # rotation_matrix: (..., 3, 3)
    batch_dim = rotation_matrix.shape[:-2]
    col1 = rotation_matrix[..., :, 0]
    col2 = rotation_matrix[..., :, 1]
    return torch.cat([col1, col2], dim=-1)

def axis_angle_to_6d(axis_angle):
    """Convert axis-angle to 6D representation."""
    # axis_angle: (..., 3)
    # Use pytorch3d or manual conversion if available, but here we use smplx/scipy logic adapted for torch
    # For batch efficiency during training, we use pytorch3d if available, else manual
    
    # Simple implementation using axis_angle -> matrix -> 6d
    # We can use kornia or pytorch3d, but to avoid deps, let's use a simple rodrigues formula or similar
    # Actually, for training data generation (in __getitem__), we can use scipy/numpy
    # But if we do it in the model/loss, we need torch. 
    # Here we only need it for GT generation in Dataset, so numpy is fine.
    
    # This function expects numpy input
    mat = R.from_rotvec(axis_angle.reshape(-1, 3)).as_matrix()
    mat = mat.reshape(axis_angle.shape[:-1] + (3, 3))
    
    col1 = mat[..., :, 0]
    col2 = mat[..., :, 1]
    return np.concatenate([col1, col2], axis=-1)

def extract_body_joints(smplx_joints):
    """
    Extract 29 body joints from SMPLX 127 joints.
    Indices: 0-24 (Body) + 25, 31, 40, 36 (Hand keypoints)
    Returns: (29, 3) centered on pelvis
    """
    # smplx_joints: (55+, 3)
    wholebody = smplx_joints[:55].copy()
    pelvis = wholebody[0]
    wholebody = wholebody - pelvis
    
    body_basic = wholebody[:25]
    hand_indices = [25, 31, 40, 36]
    hand_kps = wholebody[hand_indices]
    
    return np.concatenate([body_basic, hand_kps], axis=0)

def extract_left_hand_local_joints(smplx_joints):
    """
    Extract 16 left hand joints.
    Indices: 25-39 (Hand) + 18 (Elbow)
    Returns: (16, 3) centered on left wrist (idx 20)
    """
    wholebody = smplx_joints[:55].copy()
    pelvis = wholebody[0]
    wholebody = wholebody - pelvis
    
    l_hand = wholebody[25:40]
    l_elbow = wholebody[18:19]
    l_combined = np.concatenate([l_hand, l_elbow], axis=0)
    
    l_wrist = wholebody[20]
    return l_combined - l_wrist

def extract_right_hand_local_joints(smplx_joints):
    """
    Extract 16 right hand joints.
    Indices: 40-54 (Hand) + 19 (Elbow)
    Returns: (16, 3) centered on right wrist (idx 21)
    """
    wholebody = smplx_joints[:55].copy()
    pelvis = wholebody[0]
    wholebody = wholebody - pelvis
    
    r_hand = wholebody[40:55]
    r_elbow = wholebody[19:20]
    r_combined = np.concatenate([r_hand, r_elbow], axis=0)
    
    r_wrist = wholebody[21]
    return r_combined - r_wrist

# ============================================================================
# Dataset
# ============================================================================

class AMASS_SMPLX_Dataset(Dataset):
    def __init__(self, data_root, smplx_model_dir, num_samples=None):
        self.data_root = data_root
        self.smplx_model_dir = smplx_model_dir
        
        # Find all .npz files
        print(f"Scanning for .npz files in {data_root}...")
        self.npz_files = glob.glob(os.path.join(data_root, '**', '*.npz'), recursive=True)
        print(f"Found {len(self.npz_files)} files.")
        
        if num_samples:
            self.npz_files = self.npz_files[:num_samples]
            
        # Initialize SMPLX models (on CPU for data loading)
        # We need them to convert params to joints
        # Check available models
        available_models = glob.glob(os.path.join(smplx_model_dir, '*.npz'))
        print(f"Available SMPLX models: {available_models}")
        has_neutral = any('NEUTRAL' in f for f in available_models)
        
        self.smplx_models = {}
        
        # Helper to load model
        def load_model(gender):
            try:
                # Try standard create
                # smplx.create expects model_path to be the folder containing the model files
                # We use use_pca=False and flat_hand_mean=True to ensure we work with full axis-angle rotations
                return smplx.create(smplx_model_dir, model_type='smplx', gender=gender, use_pca=False, flat_hand_mean=True, batch_size=1)
            except Exception as e:
                print(f"Standard load failed for {gender}: {e}")
                # Try loading specific file if it exists
                candidates = [
                    os.path.join(smplx_model_dir, "smplx", f"SMPLX_{gender.upper()}.npz"),
                    os.path.join(smplx_model_dir, f"SMPLX_{gender.upper()}.npz"),
                ]
                for path in candidates:
                    if os.path.exists(path):
                        print(f"Trying to load from file: {path}")
                        try:
                            return smplx.SMPLX(model_path=path, gender=gender, use_pca=False, flat_hand_mean=True, batch_size=1)
                        except Exception as e2:
                            print(f"Failed to load from {path}: {e2}")
                return None

        print("Loading male model...")
        model = load_model('male')
        if model:
            self.smplx_models['male'] = model
            print("Male model loaded.")
        
        print("Loading female model...")
        model = load_model('female')
        if model:
            self.smplx_models['female'] = model
            print("Female model loaded.")
            
        # Skip neutral model as per user request
        print("Skipping neutral model loading (user specified no neutral data).")
        
        if not self.smplx_models:
            raise RuntimeError("No SMPLX models could be loaded! Check path and files.")

        print(f"Loaded models: {list(self.smplx_models.keys())}")

        # Pre-load PCA components for hand conversion (PCA -> Rot)
        # Since we init models with use_pca=False, they might not have components loaded.
        # We load them manually from the npz files.
        self.hand_pca_comps = {}
        for gender in ['male', 'female']:
            if gender in self.smplx_models:
                # Try to find the model file
                model_path = None
                candidates = [
                    os.path.join(smplx_model_dir, "smplx", f"SMPLX_{gender.upper()}.npz"),
                    os.path.join(smplx_model_dir, f"SMPLX_{gender.upper()}.npz"),
                ]
                for p in candidates:
                    if os.path.exists(p):
                        model_path = p
                        break
                
                if model_path:
                    try:
                        mdata = np.load(model_path, allow_pickle=True)
                        # Keys in SMPLX npz: 'hands_componentsl', 'hands_componentsr', 'hands_meanl', 'hands_meanr'
                        self.hand_pca_comps[gender] = {
                            'left': mdata['hands_componentsl'],
                            'right': mdata['hands_componentsr'],
                            'mean_l': mdata['hands_meanl'],
                            'mean_r': mdata['hands_meanr']
                        }
                        print(f"Successfully loaded PCA components for {gender} from {model_path}")
                    except Exception as e:
                        print(f"Failed to load PCA components for {gender}: {e}")
                else:
                    print(f"Could not find model file to load PCA components for {gender}")

    def __len__(self):
        return len(self.npz_files)

    def pca_to_rot(self, pca_params, gender, hand_type):
        """Convert PCA hand params to Axis-Angle rotation."""
        # pca_params: (45,)
        # components: (45, 45) usually, or (num_pca, 45)
        # mean: (45,)
        
        comps = self.hand_pca_comps[gender][hand_type]
        mean = self.hand_pca_comps[gender][f'mean_{hand_type[0]}']
        
        # If pca_params is smaller than comps, we slice comps
        n_comps = pca_params.shape[0]
        
        # rot = pca @ comps + mean
        # Note: smplx implementation: 
        # hand_pose = torch.einsum('bi,ij->bj', [betas, shapedirs]) + ... (this is shape)
        # For pose: full_hand_pose = pose_coeffs @ selected_components + hand_pose_mean
        
        rot = np.dot(pca_params, comps[:n_comps]) + mean
        return rot

    def __getitem__(self, idx):
        # Use a loop to find a valid sample to avoid RecursionError
        attempts = 0
        max_attempts = len(self)
        
        while attempts < max_attempts:
            current_idx = (idx + attempts) % len(self)
            npz_path = self.npz_files[current_idx]
            
            try:
                # Determine gender from path or data
                # Path example: .../male_37_nl_6248/...
                if 'female' in npz_path:
                    gender = 'female'
                elif 'male' in npz_path:
                    gender = 'male'
                else:
                    # Skip if gender cannot be determined or is neutral
                    attempts += 1
                    continue
                
                if gender not in self.smplx_models:
                     attempts += 1
                     continue

                data = np.load(npz_path)
                
                # Get number of frames
                n_frames = data['poses'].shape[0]
                
                # Randomly select a frame
                frame_idx = np.random.randint(0, n_frames)
                
                # Extract params
                # poses: (N, 165)
                # [0:3] global_orient
                # [3:66] body_pose (21*3)
                # [66:69] jaw
                # [69:72] leye
                # [72:75] reye
                # [75:120] lhand (45)
                # [120:165] rhand (45)
                
                poses = data['poses'][frame_idx]
                betas = data['betas'][:10]
                trans = data['trans'][frame_idx]
                
                global_orient = poses[0:3]
                body_pose = poses[3:66]
                jaw_pose = poses[66:69]
                leye_pose = poses[69:72]
                reye_pose = poses[72:75]
                lhand_pose_pca = poses[75:120]
                rhand_pose_pca = poses[120:165]
                
                # Convert Hand PCA to Rotation (Axis-Angle)
                # Note: AMASS data is stored as PCA, so we convert it to full axis-angle rotation here.
                # The resulting lhand_pose_rot is the full 45-dim rotation vector (including mean).
                lhand_pose_rot = self.pca_to_rot(lhand_pose_pca, gender, 'left')
                rhand_pose_rot = self.pca_to_rot(rhand_pose_pca, gender, 'right')
                
                # Augment Global Orient with Random Yaw
                # Generate random yaw (0 to 360 degrees)
                yaw_deg = np.random.uniform(0, 360)
                yaw_rad = np.radians(yaw_deg)
                
                # R_new = R_yaw * R_old
                # Note: SMPLX global orient is axis-angle.
                r_old = R.from_rotvec(global_orient)
                r_yaw = R.from_rotvec([0, yaw_rad, 0]) # Rotate around Y axis
                r_new = r_yaw * r_old
                global_orient_new = r_new.as_rotvec()
                
                # Prepare params for SMPLX forward
                # We need to pass full rotation for hands since we initialized with use_pca=False and flat_hand_mean=True
                # But wait, smplx.create(..., use_pca=False) expects 'body_pose' (21*3) and 'left_hand_pose' (15*3)
                
                torch_params = {
                    'betas': torch.tensor(betas, dtype=torch.float32).unsqueeze(0),
                    'global_orient': torch.tensor(global_orient_new, dtype=torch.float32).unsqueeze(0),
                    'body_pose': torch.tensor(body_pose, dtype=torch.float32).unsqueeze(0),
                    'left_hand_pose': torch.tensor(lhand_pose_rot, dtype=torch.float32).unsqueeze(0),
                    'right_hand_pose': torch.tensor(rhand_pose_rot, dtype=torch.float32).unsqueeze(0),
                    'transl': torch.tensor(trans, dtype=torch.float32).unsqueeze(0),
                    'jaw_pose': torch.tensor(jaw_pose, dtype=torch.float32).unsqueeze(0),
                    'leye_pose': torch.tensor(leye_pose, dtype=torch.float32).unsqueeze(0),
                    'reye_pose': torch.tensor(reye_pose, dtype=torch.float32).unsqueeze(0),
                }
                
                # Run SMPLX Forward to get joints
                model = self.smplx_models[gender]
                with torch.no_grad():
                    output = model(**torch_params)
                    joints = output.joints[0].numpy() # (127, 3)
                
                # Extract Input Joints
                body_joints = extract_body_joints(joints) # (29, 3)
                lhand_joints = extract_left_hand_local_joints(joints) # (16, 3)
                rhand_joints = extract_right_hand_local_joints(joints) # (16, 3)
                
                # Add noise for robustness (Denoising)
                # Body: 3cm (0.03m) noise, except root (index 0)
                body_noise = np.random.normal(scale=0.03, size=body_joints.shape)
                body_noise[0] = 0.0 # Keep pelvis at origin
                body_joints += body_noise
                
                # Hands: 1cm  noise
                lhand_noise = np.random.normal(scale=0.01, size=lhand_joints.shape)
                lhand_joints += lhand_noise
                
                rhand_noise = np.random.normal(scale=0.01, size=rhand_joints.shape)
                rhand_joints += rhand_noise
                
                # Prepare GT (6D Rotations)
                # Body: Global (1) + Body (21) = 22 rotations -> 22 * 6 = 132
                # Hands: 15 rotations -> 15 * 6 = 90
                
                # Global Orient 6D
                global_orient_6d = axis_angle_to_6d(global_orient_new) # (6,)
                
                # Body Pose 6D
                body_pose_6d = axis_angle_to_6d(body_pose.reshape(-1, 3)).flatten() # (21*6,)
                
                # Hand Pose (Axis-Angle, 45 dims)
                # We use the original axis-angle representation to match the main pipeline's preprocessing
                
                # Concatenate Targets
                target_body = np.concatenate([global_orient_6d, body_pose_6d]) # (132,)
                target_lhand = lhand_pose_rot # (45,)
                target_rhand = rhand_pose_rot # (45,)
                
                # Flatten Inputs
                input_body = np.concatenate([betas, body_joints.flatten()]) # 10 + 29*3 = 97
                input_lhand = np.concatenate([betas, lhand_joints.flatten()]) # 10 + 16*3 = 58
                input_rhand = np.concatenate([betas, rhand_joints.flatten()]) # 10 + 16*3 = 58
                
                return {
                    'input_body': torch.tensor(input_body, dtype=torch.float32),
                    'input_lhand': torch.tensor(input_lhand, dtype=torch.float32),
                    'input_rhand': torch.tensor(input_rhand, dtype=torch.float32),
                    'target_body': torch.tensor(target_body, dtype=torch.float32),
                    'target_lhand': torch.tensor(target_lhand, dtype=torch.float32),
                    'target_rhand': torch.tensor(target_rhand, dtype=torch.float32)
                }
                
            except Exception as e:
                # print(f"Error loading {npz_path}: {e}")
                attempts += 1
                continue
        
        # If we failed all attempts
        raise RuntimeError(f"Failed to load any valid sample after {max_attempts} attempts")# ============================================================================
# Model
# ============================================================================

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=512, num_layers=3):
        super().__init__()
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(0.1))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.1))
            
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

class IKNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        # Body MLP
        # Input: Shape(10) + BodyJoints(29*3) = 97
        # Output: Global(6) + Body(21*6) = 132
        self.body_mlp = MLP(
            input_dim=10 + config['num_body_joints'] * 3,
            output_dim=6 + 21 * 6,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers']
        )
        
        # Left Hand MLP
        # Input: Shape(10) + HandJoints(16*3) = 58
        # Output: Hand(15*3) = 45 (Axis-Angle)
        self.left_hand_mlp = MLP(
            input_dim=10 + config['num_hand_joints'] * 3,
            output_dim=15 * 3,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers']
        )
        
        # Right Hand MLP
        # Input: Shape(10) + HandJoints(16*3) = 58
        # Output: Hand(15*3) = 45 (Axis-Angle)
        self.right_hand_mlp = MLP(
            input_dim=10 + config['num_hand_joints'] * 3,
            output_dim=15 * 3,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers']
        )
        
    def forward(self, input_body, input_lhand, input_rhand):
        pred_body = self.body_mlp(input_body)
        pred_lhand = self.left_hand_mlp(input_lhand)
        pred_rhand = self.right_hand_mlp(input_rhand)
        return pred_body, pred_lhand, pred_rhand

# ============================================================================
# Training Loop
# ============================================================================

def train():
    # Setup
    os.makedirs(CONFIG['save_dir'], exist_ok=True)
    device = torch.device(CONFIG['device'])
    
    # Dataset
    dataset = AMASS_SMPLX_Dataset(CONFIG['data_root'], CONFIG['smplx_model_dir'])
    dataloader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=CONFIG['num_workers'])
    
    # Model
    model = IKNet(CONFIG).to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    
    # Loss
    criterion = nn.MSELoss()
    
    print("Starting training...")
    
    for epoch in range(CONFIG['epochs']):
        model.train()
        total_loss = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        for batch in pbar:
            # Move to device
            input_body = batch['input_body'].to(device)
            input_lhand = batch['input_lhand'].to(device)
            input_rhand = batch['input_rhand'].to(device)
            
            target_body = batch['target_body'].to(device)
            target_lhand = batch['target_lhand'].to(device)
            target_rhand = batch['target_rhand'].to(device)
            
            # Forward
            pred_body, pred_lhand, pred_rhand = model(input_body, input_lhand, input_rhand)
            
            # Loss
            loss_body = criterion(pred_body, target_body)
            loss_lhand = criterion(pred_lhand, target_lhand)
            loss_rhand = criterion(pred_rhand, target_rhand)
            
            loss = loss_body + loss_lhand + loss_rhand
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item(), 'b_loss': loss_body.item()})
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.6f}")
        
        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            save_path = os.path.join(CONFIG['save_dir'], f"iknet_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, save_path)
            print(f"Saved checkpoint to {save_path}")

    # Save final model
    final_path = os.path.join(CONFIG['save_dir'], "iknet_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Training complete. Final model saved to {final_path}")

if __name__ == '__main__':
    train()
