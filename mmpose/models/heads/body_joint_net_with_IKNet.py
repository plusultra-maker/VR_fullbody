# Copyright (c) OpenMMLab. All rights reserved.
"""
Body Joint Network for Direct 3D Joint Position Prediction

This head predicts 3D joint positions directly instead of SMPLX parameters.
Architecture:
1. Shape head: Outputs shape parameters (10D) - still needed for potential IKNet
2. Body pose head: Outputs 25 body joint positions (75D) directly
3. Left hand head: Outputs 15 hand joint positions (45D) in wrist-local coordinates
4. Right hand head: Outputs 15 hand joint positions (45D) in wrist-local coordinates

Loss: Direct MPJPE loss on joint positions, no parameter loss (except shape)
"""

import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule
import numpy as np

from ..builder import HEADS
from mmpose.utils.smplx_utils import compute_mpjpe


def make_linear_layers(feat_dims, relu_final=True, use_bn=False):
    """
    Create a sequence of linear layers with optional BatchNorm and ReLU.
    
    Args:
        feat_dims (list): List of feature dimensions [in_dim, hidden1, hidden2, ..., out_dim]
        relu_final (bool): Whether to apply ReLU after the final layer
        use_bn (bool): Whether to use BatchNorm between layers
    
    Returns:
        nn.Sequential: Sequential container of layers
    """
    layers = []
    for i in range(len(feat_dims) - 1):
        layers.append(nn.Linear(feat_dims[i], feat_dims[i + 1]))
        
        # Add BatchNorm if requested (except for final layer)
        if use_bn and i < len(feat_dims) - 2:
            layers.append(nn.BatchNorm1d(feat_dims[i + 1]))
        
        # Add ReLU activation
        if i < len(feat_dims) - 2:  # Not the final layer
            layers.append(nn.ReLU(inplace=True))
        elif relu_final:  # Final layer with relu_final=True
            layers.append(nn.ReLU(inplace=True))
    
    return nn.Sequential(*layers)

# ============================================================================
# IKNet Components (Copied from scripts/train_iknet.py)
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
        
        # Get gender_dim from config, default to 0 for backward compatibility
        gender_dim = config.get('gender_dim', 0)
        
        # Body MLP
        # Input: Shape(10) + BodyJoints(29*3) + Gender(2) = 99
        # Output: Global(6) + Body(21*6) = 132
        self.body_mlp = MLP(
            input_dim=10 + config['num_body_joints'] * 3 + gender_dim,
            output_dim=6 + 21 * 6,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers']
        )
        
        # Left Hand MLP
        # Input: Shape(10) + HandJoints(16*3) + Gender(2) = 60
        # Output: Hand(15*3) = 45 (Axis-Angle)
        self.left_hand_mlp = MLP(
            input_dim=10 + config['num_hand_joints'] * 3 + gender_dim,
            output_dim=15 * 3,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers']
        )
        
        # Right Hand MLP
        # Input: Shape(10) + HandJoints(16*3) + Gender(2) = 60
        # Output: Hand(15*3) = 45 (Axis-Angle)
        self.right_hand_mlp = MLP(
            input_dim=10 + config['num_hand_joints'] * 3 + gender_dim,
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
# Rotation Helpers
# ============================================================================

def batch_rodrigues(theta):
    """Convert axis-angle representation to rotation matrix."""
    # theta: N x 3
    l1norm = torch.norm(theta + 1e-8, p=2, dim=1)
    angle = l1norm.unsqueeze(1)
    normalized = torch.div(theta, angle)
    angle = angle * 0.5
    v_cos = torch.cos(angle)
    v_sin = torch.sin(angle)
    quat = torch.cat([v_cos, v_sin * normalized], dim=1)
    return quat_to_rotmat(quat)

def quat_to_rotmat(quat):
    """Convert quaternion to rotation matrix."""
    # quat: N x 4 (w, x, y, z)
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    w2, x2, y2, z2 = w.pow(2), x.pow(2), y.pow(2), z.pow(2)
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z
    
    rotMat = torch.stack([w2 + x2 - y2 - z2, 2*xy - 2*wz, 2*wy + 2*xz,
                          2*wz + 2*xy, w2 - x2 + y2 - z2, 2*yz - 2*wx,
                          2*xz - 2*wy, 2*wx + 2*yz, w2 - x2 - y2 + z2], dim=1).reshape(quat.shape[0], 3, 3)
    return rotMat

def rotation_matrix_to_6d(x):
    """Convert 3x3 rotation matrix to 6D representation."""
    # x: (B, 3, 3)
    return x[:, :, :2].reshape(-1, 6)

def axis_angle_to_6d(axis_angle):
    """Convert axis-angle to 6D representation."""
    # axis_angle: (B, 3)
    mat = batch_rodrigues(axis_angle)
    return rotation_matrix_to_6d(mat)


@HEADS.register_module()
class BodyJointNetWithIKNet(BaseModule):
    """
    Body Joint Network for Direct 3D Joint Position Prediction
    
    ⭐⭐⭐ 新思路：直接预测关节位置 + IKNet（本版本仅实现joint prediction）⭐⭐⭐
    
    架构：
    1. **Shared MLP**: 所有task tokens先通过共享的2层MLP（768→512→512）
    2. **Task-Specific Heads**: 
       - Shape Head: 512 → 10 (仍输出shape参数，后续IKNet需要)
       - Body Joint Head: 512 → 75 (25个关节 × 3维坐标)
       - Left Hand Joint Head: 512 → 45 (15个关节 × 3维坐标，wrist-local)
       - Right Hand Joint Head: 512 → 45 (15个关节 × 3维坐标，wrist-local)
    
    优势：
    - 直接预测joint positions，避免参数化带来的约束
    - 更直观的优化目标（MPJPE）
    - 为后续IKNet做准备（IKNet: joint pos → SMPLX params）
    
    Args:
        feat_dim (int): Task token特征维度. Default: 768
        hidden_dim (int): Shared MLP隐藏层维度. Default: 512
        
        # Task tokens配置
        num_shape_tokens (int): Shape tokens数量. Default: 1
        num_body_pose_tokens (int): Body pose tokens数量. Default: 1
        num_left_hand_tokens (int): Left hand tokens数量. Default: 1
        num_right_hand_tokens (int): Right hand tokens数量. Default: 1
        
        dropout (float): Dropout比例. Default: 0.1
        
        # Loss权重配置
        loss_weight_shape (float): Shape loss权重. Default: 0.1
        loss_weight_joint_body (float): Body joints MPJPE loss权重. Default: 1.0
        loss_weight_joint_left_hand (float): Left hand joints MPJPE loss权重. Default: 1.0
        loss_weight_joint_right_hand (float): Right hand joints MPJPE loss权重. Default: 1.0
        
        # IKNet Config
        iknet_checkpoint (str): Path to pretrained IKNet checkpoint. Default: None
        loss_weight_ik_body (float): IKNet body rotation loss weight. Default: 1.0
        loss_weight_ik_hand (float): IKNet hand rotation loss weight. Default: 1.0
    """
    
    def __init__(self,
                 feat_dim=768,
                 hidden_dim=512,
                 
                 # Task tokens配置（不再需要global_orient token）
                 num_shape_tokens=1,
                 num_body_pose_tokens=1,
                 num_left_hand_tokens=1,
                 num_right_hand_tokens=1,
                 
                 # Joint numbers
                 num_body_joints=25, # Changed to 25 to match GT
                 num_hand_joints=16, # This is for IKNet input, but head output is 15. Wait.
                 # The head outputs 15 hand joints. IKNet needs 16.
                 # I will keep this as 15 for the head output definition.
                 
                 dropout=0.1,
                 
                 # Loss权重配置
                 loss_weight_shape=0.1,
                 loss_weight_joint_body=1.0,
                 loss_weight_joint_left_hand=1.0,
                 loss_weight_joint_right_hand=1.0,
                 
                 # IKNet
                 iknet_checkpoint=None,
                 use_gender_in_iknet=True,  # Set to False for old checkpoints without gender
                 loss_weight_ik_body=1.0,
                 loss_weight_ik_hand=1.0,
                 
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        
        # Task tokens配置
        self.num_shape_tokens = num_shape_tokens
        self.num_body_pose_tokens = num_body_pose_tokens
        self.num_left_hand_tokens = num_left_hand_tokens
        self.num_right_hand_tokens = num_right_hand_tokens
        
        # Joint numbers
        # Note: Head outputs 25 body joints and 15 hand joints to match GT
        # IKNet internally constructs:
        #   - 29 body joints from body(25) + 4 hand keypoints
        #   - 16 hand joints from fingers(15) + 1 elbow from body joints
        self.num_body_joints = num_body_joints # 25 (matches GT)
        self.num_hand_joints_out = num_hand_joints # 15 (matches GT, for Head output)
        self.num_hand_joints = 16 # 16 (for IKNet input: 15 fingers + 1 elbow)
        
        # Loss权重
        self.loss_weight_shape = loss_weight_shape
        self.loss_weight_joint_body = loss_weight_joint_body
        self.loss_weight_joint_left_hand = loss_weight_joint_left_hand
        self.loss_weight_joint_right_hand = loss_weight_joint_right_hand
        
        self.iknet_checkpoint = iknet_checkpoint
        self.use_gender_in_iknet = use_gender_in_iknet
        self.loss_weight_ik_body = loss_weight_ik_body
        self.loss_weight_ik_hand = loss_weight_ik_hand
        
        # ============================================================================
        # ⭐⭐⭐ 架构：Shared MLP + Joint Position Heads ⭐⭐⭐
        # ============================================================================
        
        # ============ Shared MLP (处理所有task tokens) ============
        self.shared_mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # ============ Task-Specific Heads ============
        
        # Head 1: Shape Head (仍输出shape参数，后续IKNet需要)
        # Input: (B, hidden_dim) → Output: (B, 10)
        self.shape_head = nn.Linear(hidden_dim, 10)
        
        # Head 2: Body Joint Position Head (新！直接输出25个关节位置)
        # Input: (B, hidden_dim) → Output: (B, num_body_joints * 3)
        self.body_joint_head = nn.Linear(hidden_dim, self.num_body_joints * 3)
        
        # Head 3: Left Hand Joint Position Head (新！直接输出15个关节位置)
        # Input: (B, hidden_dim) → Output: (B, num_hand_joints * 3)
        self.left_hand_joint_head = nn.Linear(hidden_dim, self.num_hand_joints_out * 3)
        
        # Head 4: Right Hand Joint Position Head (新！直接输出15个关节位置)
        # Input: (B, hidden_dim) → Output: (B, num_hand_joints * 3)
        self.right_hand_joint_head = nn.Linear(hidden_dim, self.num_hand_joints_out * 3)
        
        # ============ IKNet ============
        if self.iknet_checkpoint:
            ik_config = {
                'hidden_dim': 512,
                'num_layers': 3,
                'num_body_joints': 29, # IKNet expects 29
                'num_hand_joints': 16, # IKNet expects 16
                'gender_dim': 2 if self.use_gender_in_iknet else 0, # Gender one-hot encoding
            }
            self.iknet = IKNet(ik_config)
            # self.load_iknet_checkpoint() # Moved to init_weights
            
            # Freeze IKNet? Usually we want to finetune it or keep it frozen.
            # User said "finetune... end-to-end". So we do NOT freeze.
        else:
            self.iknet = None

    def load_iknet_checkpoint(self):
        print(f"Loading IKNet checkpoint from {self.iknet_checkpoint}...")
        state_dict = torch.load(self.iknet_checkpoint, map_location='cpu')
        
        # Handle if state_dict is inside a key like 'model_state_dict'
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
            
        # Load
        missing, unexpected = self.iknet.load_state_dict(state_dict, strict=False)
        print(f"IKNet loaded. Missing: {missing}, Unexpected: {unexpected}")
    
    def init_weights(self):
        """Initialize weights with Xavier uniform for linear layers."""
        super().init_weights()
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Load IKNet checkpoint AFTER initialization to avoid overwriting
        if self.iknet_checkpoint:
            self.load_iknet_checkpoint()
    
    def prepare_iknet_input(self, shape, body_joints, left_hand_joints, right_hand_joints, gender=None):
        """
        Prepare input for IKNet from predicted joints.
        
        Args:
            shape: (B, 10)
            body_joints: (B, 25, 3) - Pelvis centered
            left_hand_joints: (B, 15, 3) - Wrist local
            right_hand_joints: (B, 15, 3) - Wrist local
            gender: (B, 2) - Gender one-hot encoding [male=[1,0], female=[0,1]]
                    If None, uses neutral encoding [0.5, 0.5] for all samples
            
        Returns:
            input_body: (B, 10 + 29*3 + 2) = (B, 99)
            input_lhand: (B, 10 + 16*3 + 2) = (B, 60)
            input_rhand: (B, 10 + 16*3 + 2) = (B, 60)
        """
        batch_size = shape.shape[0]
        device = shape.device
        
        # Gender encoding: Use neutral [0.5, 0.5] if not provided
        if gender is None:
            gender = torch.full((batch_size, 2), 0.5, dtype=torch.float32, device=device)
        
        # Body joints should be 25, hand joints should be 15
        # IKNet expects 29 body joints: 25 body + 4 hand keypoints
        # IKNet expects 16 hand joints: 15 fingers + 1 elbow (already in wrist-local)
        
        # 1. Construct Body Input (29 joints)
        # Need: 0-24 (Body 25) + Left Index1, Left Pinky1, Right Index1, Right Pinky1
        # Hand joint indices (in 15-finger hand, 0-based):
        #   Index1 = 0 (Index finger first joint)
        #   Pinky1 = 6 (Pinky first joint, after Middle=2,3 Ring=4,5)
        # Wait, let me recalculate based on SMPLX hand joint order:
        # SMPLX hand order: Index(0-2), Middle(3-5), Pinky(6-8), Ring(9-11), Thumb(12-14)
        # So Index1=0, Pinky1=6
        
        # Get Global Wrist Positions from body joints
        l_wrist_global = body_joints[:, 20:21, :] # (B, 1, 3)
        r_wrist_global = body_joints[:, 21:22, :] # (B, 1, 3)
        
        # Hand joints are wrist-local, first 15 are fingers, 16th is elbow
        # Extract finger joints (first 15)
        l_fingers = left_hand_joints[:, :15, :] # (B, 15, 3)
        r_fingers = right_hand_joints[:, :15, :] # (B, 15, 3)
        
        # Convert finger joints to global (pelvis-centered)
        l_fingers_global = l_fingers + l_wrist_global # (B, 15, 3)
        r_fingers_global = r_fingers + r_wrist_global # (B, 15, 3)
        
        # Extract the 4 keypoints: Left Index1(0), Left Pinky1(6), Right Index1(0), Right Pinky1(6)
        l_index1 = l_fingers_global[:, 0:1, :] # (B, 1, 3)
        l_pinky1 = l_fingers_global[:, 6:7, :] # (B, 1, 3)
        r_index1 = r_fingers_global[:, 0:1, :] # (B, 1, 3)
        r_pinky1 = r_fingers_global[:, 6:7, :] # (B, 1, 3)
        
        extra_joints = torch.cat([l_index1, l_pinky1, r_index1, r_pinky1], dim=1) # (B, 4, 3)
        
        # Concatenate to form 29 body joints for IKNet
        body_joints_29 = torch.cat([body_joints[:, :25, :], extra_joints], dim=1) # (B, 29, 3)
        
        # Flatten body joints
        body_joints_flat = body_joints_29.reshape(batch_size, -1)
        
        # 2. Construct Left Hand Input (16 joints = 15 fingers + 1 elbow)
        # Hand joints from Head are (B, 15, 3) - just fingers, wrist-local
        # Need to add elbow (wrist-local) from body joints
        
        # Left Elbow (index 18) in body joints (pelvis-centered)
        l_elbow_global = body_joints[:, 18:19, :]
        l_elbow_local = l_elbow_global - l_wrist_global  # Convert to wrist-local
        
        # Combine: 15 fingers + 1 elbow = 16
        l_combined = torch.cat([left_hand_joints, l_elbow_local], dim=1)  # (B, 16, 3)
        l_combined_flat = l_combined.reshape(batch_size, -1)
        
        # 3. Construct Right Hand Input (16 joints = 15 fingers + 1 elbow)
        # Right Elbow (index 19) in body joints (pelvis-centered)
        r_elbow_global = body_joints[:, 19:20, :]
        r_elbow_local = r_elbow_global - r_wrist_global  # Convert to wrist-local
        
        # Combine: 15 fingers + 1 elbow = 16
        r_combined = torch.cat([right_hand_joints, r_elbow_local], dim=1)  # (B, 16, 3)
        r_combined_flat = r_combined.reshape(batch_size, -1)
        
        # Add gender if enabled
        if self.use_gender_in_iknet:
            input_body = torch.cat([shape, body_joints_flat, gender], dim=1)  # (B, 10+87+2=99)
            input_lhand = torch.cat([shape, l_combined_flat, gender], dim=1)  # (B, 10+48+2=60)
            input_rhand = torch.cat([shape, r_combined_flat, gender], dim=1)  # (B, 10+48+2=60)
        else:
            input_body = torch.cat([shape, body_joints_flat], dim=1)  # (B, 10+87=97)
            input_lhand = torch.cat([shape, l_combined_flat], dim=1)  # (B, 10+48=58)
            input_rhand = torch.cat([shape, r_combined_flat], dim=1)  # (B, 10+48=58)
        
        return input_body, input_lhand, input_rhand

    def forward(self, fused_task_tokens, gender=None):
        """
        Forward pass to predict 3D joint positions directly.
        
        ⭐⭐⭐ 新架构：直接预测关节位置，不经过SMPLX参数化 ⭐⭐⭐
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
                Token layout: [shape (1) | body_pose (1) | left_hand (1) | right_hand (1)]
                Note: 不再需要global_orient token
            gender (Tensor, optional): Gender one-hot encoding (B, 2) for IKNet
        
        Returns:
            dict: Dictionary of predictions
                - 'shape': (B, 10) - Shape parameters (保留用于后续IKNet)
                - 'body_joints_3d': (B, num_body_joints, 3) - Body joint positions (pelvis-centered)
                - 'left_hand_joints_3d': (B, num_hand_joints, 3) - Left hand joint positions (wrist-local)
                - 'right_hand_joints_3d': (B, num_hand_joints, 3) - Right hand joint positions (wrist-local)
        """
        batch_size = fused_task_tokens.shape[0]
        
        # ============================================================================
        # Split 4 independent task tokens
        # Layout: [shape | body_pose | left_hand | right_hand]
        # ============================================================================
        start_idx = 0
        
        # 1. Shape tokens: [0:num_shape_tokens]
        shape_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_shape_tokens, :]
        start_idx += self.num_shape_tokens
        
        # 2. Body pose tokens
        body_pose_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_body_pose_tokens, :]
        start_idx += self.num_body_pose_tokens
        
        # 3. Left hand tokens
        left_hand_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_left_hand_tokens, :]
        start_idx += self.num_left_hand_tokens
        
        # 4. Right hand tokens
        right_hand_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_right_hand_tokens, :]
        
        # ============================================================================
        # Process through shared MLP + task-specific heads
        # ============================================================================
        
        # Flatten tokens: (B, num_tokens, feat_dim) → (B, feat_dim)
        shape_feat = shape_tokens.squeeze(1)  # (B, feat_dim)
        body_pose_feat = body_pose_tokens.squeeze(1)  # (B, feat_dim)
        left_hand_feat = left_hand_tokens.squeeze(1)  # (B, feat_dim)
        right_hand_feat = right_hand_tokens.squeeze(1)  # (B, feat_dim)
        
        # Pass through shared MLP: (B, feat_dim) → (B, hidden_dim)
        shape_shared = self.shared_mlp(shape_feat)
        body_pose_shared = self.shared_mlp(body_pose_feat)
        left_hand_shared = self.shared_mlp(left_hand_feat)
        right_hand_shared = self.shared_mlp(right_hand_feat)
        
        # Task-specific heads: (B, hidden_dim) → (B, output_dim)
        shape_param = self.shape_head(shape_shared)  # (B, 10)
        body_joints_flat = self.body_joint_head(body_pose_shared)  # (B, num_body_joints * 3)
        left_hand_joints_flat = self.left_hand_joint_head(left_hand_shared)  # (B, num_hand_joints * 3)
        right_hand_joints_flat = self.right_hand_joint_head(right_hand_shared)  # (B, num_hand_joints * 3)
        
        # Reshape joint positions: (B, N*3) → (B, N, 3)
        body_joints_3d = body_joints_flat.reshape(batch_size, self.num_body_joints, 3)  # (B, num_body_joints, 3)
        left_hand_joints_3d = left_hand_joints_flat.reshape(batch_size, self.num_hand_joints_out, 3)  # (B, num_hand_joints, 3)
        right_hand_joints_3d = right_hand_joints_flat.reshape(batch_size, self.num_hand_joints_out, 3)  # (B, num_hand_joints, 3)
        
        output = {
            'shape': shape_param,  # (B, 10) - 保留用于后续IKNet
            'body_joints_3d': body_joints_3d,  # (B, num_body_joints, 3) - pelvis-centered
            'left_hand_joints_3d': left_hand_joints_3d,  # (B, num_hand_joints, 3) - wrist-local
            'right_hand_joints_3d': right_hand_joints_3d,  # (B, num_hand_joints, 3) - wrist-local
        }
        
        # ============ IKNet Forward ============
        if self.iknet is not None:
            input_body, input_lhand, input_rhand = self.prepare_iknet_input(
                shape_param, body_joints_3d, left_hand_joints_3d, right_hand_joints_3d,
                gender=gender  # Pass gender to IKNet
            )
            
            pred_body_rot, pred_lhand_rot, pred_rhand_rot = self.iknet(input_body, input_lhand, input_rhand)
            
            output['pred_body_rot'] = pred_body_rot # (B, 132) -> 6 (global) + 21*6 (body)
            output['pred_lhand_rot'] = pred_lhand_rot # (B, 45) -> 15*3 (axis-angle)
            output['pred_rhand_rot'] = pred_rhand_rot # (B, 45) -> 15*3 (axis-angle)
            
        return output
    
    def get_loss(self, output, target, target_weight=None,
                 target_joints_3d_body=None,
                 target_joints_3d_left_hand=None,
                 target_joints_3d_right_hand=None):
        """
        Calculate loss for predicted joint positions.
        
        ⭐⭐⭐ 新方案：直接计算joint position MPJPE loss，无参数loss ⭐⭐⭐
        
        Args:
            output (dict): Predicted joint positions from forward()
            target (dict): Ground truth (包含shape参数)
            target_weight (dict, optional): Deprecated
            target_joints_3d_body (Tensor, optional): GT body joints (B, 25, 3)
            target_joints_3d_left_hand (Tensor, optional): GT left hand joints (B, 15, 3)
            target_joints_3d_right_hand (Tensor, optional): GT right hand joints (B, 15, 3)
        
        Returns:
            dict: Dictionary of losses
                - shape_loss: L1 loss for shape parameters
                - mpjpe_loss_body: MPJPE loss for body joints (25)
                - mpjpe_loss_left_hand: MPJPE loss for left hand joints (15)
                - mpjpe_loss_right_hand: MPJPE loss for right hand joints (15)
        """
        losses = {}
        
        # ============ Shape Parameter Loss ============
        # Shape仍需要参数loss（用于后续IKNet）
        if 'shape' in output:
            gt_betas = None
            if 'smplx_betas' in target:
                gt_betas = target['smplx_betas']
            elif 'betas' in target:
                gt_betas = target['betas']
            elif 'smplx_params' in target and 'betas' in target['smplx_params']:
                gt_betas = target['smplx_params']['betas']
            elif 'shape' in target:
                gt_betas = target['shape']
                
            if gt_betas is not None:
                losses['shape_loss'] = nn.functional.l1_loss(output['shape'], gt_betas) * self.loss_weight_shape
        
        # ============ Body Joint Loss ============
        if 'body_joints_3d' in output and target_joints_3d_body is not None:
            pred_body = output['body_joints_3d']
            gt_body = target_joints_3d_body
            
            # Align shapes (handle both Pred > GT and GT > Pred)
            min_joints = min(pred_body.shape[1], gt_body.shape[1])
            pred_body = pred_body[:, :min_joints, :]
            gt_body = gt_body[:, :min_joints, :]
                
            mpjpe_body, _ = compute_mpjpe(
                pred_body,
                gt_body,
                align_root=False  # Already pelvis-centered
            )
            losses['mpjpe_loss_body'] = mpjpe_body * self.loss_weight_joint_body
        
        # Loss 2: Left Hand Joint MPJPE (15 joints, wrist-local)
        if 'left_hand_joints_3d' in output and target_joints_3d_left_hand is not None:
            pred_lhand = output['left_hand_joints_3d']
            gt_lhand = target_joints_3d_left_hand
            
            # Align shapes
            min_joints = min(pred_lhand.shape[1], gt_lhand.shape[1])
            pred_lhand = pred_lhand[:, :min_joints, :]
            gt_lhand = gt_lhand[:, :min_joints, :]
                
            mpjpe_left_hand, _ = compute_mpjpe(
                pred_lhand,
                gt_lhand,
                align_root=False  # Already wrist-local
            )
            losses['mpjpe_loss_left_hand'] = mpjpe_left_hand * self.loss_weight_joint_left_hand
        
        # Loss 3: Right Hand Joint MPJPE (15 joints, wrist-local)
        if 'right_hand_joints_3d' in output and target_joints_3d_right_hand is not None:
            pred_rhand = output['right_hand_joints_3d']
            gt_rhand = target_joints_3d_right_hand
            
            # Align shapes
            min_joints = min(pred_rhand.shape[1], gt_rhand.shape[1])
            pred_rhand = pred_rhand[:, :min_joints, :]
            gt_rhand = gt_rhand[:, :min_joints, :]
                
            mpjpe_right_hand, _ = compute_mpjpe(
                pred_rhand,
                gt_rhand,
                align_root=False  # Already wrist-local
            )
            losses['mpjpe_loss_right_hand'] = mpjpe_right_hand * self.loss_weight_joint_right_hand
            
        # ============ IKNet Rotation Losses ============
        if 'pred_body_rot' in output:
            # 1. Body Rotations (Global + Body Pose)
            gt_body_rot = None
            
            # Case A: Pre-calculated 6D rotations (Preferred)
            if 'global_orient_6d' in target and 'body_pose_6d' in target:
                gt_global_orient_6d = target['global_orient_6d'] # (B, 6)
                gt_body_pose_6d = target['body_pose_6d'] # (B, 126)
                gt_body_rot = torch.cat([gt_global_orient_6d, gt_body_pose_6d], dim=1) # (B, 132)
            
            # Case B: Convert from axis-angle (Fallback)
            elif 'smplx_params' in target:
                smplx_params = target['smplx_params']
                gt_global_orient = smplx_params['global_orient'] # (B, 3)
                gt_body_pose = smplx_params['body_pose'] # (B, 63)
                
                gt_global_orient_6d = axis_angle_to_6d(gt_global_orient)
                gt_body_pose_6d = axis_angle_to_6d(gt_body_pose.reshape(-1, 3)).reshape(gt_body_pose.shape[0], -1)
                gt_body_rot = torch.cat([gt_global_orient_6d, gt_body_pose_6d], dim=1)
            
            if gt_body_rot is not None:
                loss_ik_body = nn.functional.mse_loss(output['pred_body_rot'], gt_body_rot)
                losses['loss_ik_body'] = loss_ik_body * self.loss_weight_ik_body
            
            # 2. Left Hand Rotations (Axis-Angle, 45 dims)
            gt_lhand_pose = None
            if 'smplx_params' in target and 'left_hand_pose' in target['smplx_params']:
                gt_lhand_pose = target['smplx_params']['left_hand_pose'] # (B, 45)
            elif 'left_hand_pose' in target:
                gt_lhand_pose = target['left_hand_pose']
            
            if gt_lhand_pose is not None:
                loss_ik_lhand = nn.functional.mse_loss(output['pred_lhand_rot'], gt_lhand_pose)
                losses['loss_ik_lhand'] = loss_ik_lhand * self.loss_weight_ik_hand
                
            # 3. Right Hand Rotations (Axis-Angle, 45 dims)
            gt_rhand_pose = None
            if 'smplx_params' in target and 'right_hand_pose' in target['smplx_params']:
                gt_rhand_pose = target['smplx_params']['right_hand_pose'] # (B, 45)
            elif 'right_hand_pose' in target:
                gt_rhand_pose = target['right_hand_pose']
            
            if gt_rhand_pose is not None:
                loss_ik_rhand = nn.functional.mse_loss(output['pred_rhand_rot'], gt_rhand_pose)
                losses['loss_ik_rhand'] = loss_ik_rhand * self.loss_weight_ik_hand
        
        return losses
    
    def forward_train(self, fused_task_tokens, target, target_weight=None,
                     target_joints_3d_body=None,
                     target_joints_3d_left_hand=None,
                     target_joints_3d_right_hand=None):
        """
        Forward pass for training with loss calculation.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
            target (dict): Ground truth
            target_weight (dict, optional): Deprecated
            target_joints_3d_body (Tensor, optional): GT body joints (B, 25, 3)
            target_joints_3d_left_hand (Tensor, optional): GT left hand joints (B, 15, 3)
            target_joints_3d_right_hand (Tensor, optional): GT right hand joints (B, 15, 3)
        
        Returns:
            tuple: (output, losses)
        """
        output = self.forward(fused_task_tokens)
        losses = self.get_loss(
            output, target, target_weight,
            target_joints_3d_body=target_joints_3d_body,
            target_joints_3d_left_hand=target_joints_3d_left_hand,
            target_joints_3d_right_hand=target_joints_3d_right_hand
        )
        return output, losses
    
    def forward_test(self, fused_task_tokens):
        """Forward pass for testing/inference."""
        return self.forward(fused_task_tokens)
