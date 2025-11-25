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


@HEADS.register_module()
class BodyJointNet(BaseModule):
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
                 num_body_joints=29,
                 num_hand_joints=16,
                 
                 dropout=0.1,
                 
                 # Loss权重配置
                 loss_weight_shape=0.1,
                 loss_weight_joint_body=1.0,
                 loss_weight_joint_left_hand=1.0,
                 loss_weight_joint_right_hand=1.0,
                 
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
        self.num_body_joints = num_body_joints
        self.num_hand_joints = num_hand_joints
        
        # Loss权重
        self.loss_weight_shape = loss_weight_shape
        self.loss_weight_joint_body = loss_weight_joint_body
        self.loss_weight_joint_left_hand = loss_weight_joint_left_hand
        self.loss_weight_joint_right_hand = loss_weight_joint_right_hand
        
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
        self.left_hand_joint_head = nn.Linear(hidden_dim, self.num_hand_joints * 3)
        
        # Head 4: Right Hand Joint Position Head (新！直接输出15个关节位置)
        # Input: (B, hidden_dim) → Output: (B, num_hand_joints * 3)
        self.right_hand_joint_head = nn.Linear(hidden_dim, self.num_hand_joints * 3)
    
    def init_weights(self):
        """Initialize weights with Xavier uniform for linear layers."""
        super().init_weights()
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, fused_task_tokens):
        """
        Forward pass to predict 3D joint positions directly.
        
        ⭐⭐⭐ 新架构：直接预测关节位置，不经过SMPLX参数化 ⭐⭐⭐
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
                Token layout: [shape (1) | body_pose (1) | left_hand (1) | right_hand (1)]
                Note: 不再需要global_orient token
        
        Returns:
            dict: Dictionary of predictions
                - 'shape': (B, 10) - Shape parameters (保留用于后续IKNet)
                - 'body_joints_3d': (B, 25, 3) - Body joint positions (pelvis-centered)
                - 'left_hand_joints_3d': (B, 15, 3) - Left hand joint positions (wrist-local)
                - 'right_hand_joints_3d': (B, 15, 3) - Right hand joint positions (wrist-local)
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
        left_hand_joints_3d = left_hand_joints_flat.reshape(batch_size, self.num_hand_joints, 3)  # (B, num_hand_joints, 3)
        right_hand_joints_3d = right_hand_joints_flat.reshape(batch_size, self.num_hand_joints, 3)  # (B, num_hand_joints, 3)
        
        # Return dict
        return {
            'shape': shape_param,  # (B, 10) - 保留用于后续IKNet
            'body_joints_3d': body_joints_3d,  # (B, num_body_joints, 3) - pelvis-centered
            'left_hand_joints_3d': left_hand_joints_3d,  # (B, num_hand_joints, 3) - wrist-local
            'right_hand_joints_3d': right_hand_joints_3d,  # (B, num_hand_joints, 3) - wrist-local
        }
    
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
        if 'shape' in output and 'shape' in target:
            shape_loss = nn.functional.l1_loss(output['shape'], target['shape'])
            losses['shape_loss'] = shape_loss * self.loss_weight_shape
        elif 'shape' in output and 'betas' in target:
            shape_loss = nn.functional.l1_loss(output['shape'], target['betas'])
            losses['shape_loss'] = shape_loss * self.loss_weight_shape
        
        # ============ 3D Joint Position MPJPE Losses ============
        
        # Loss 1: Body Joint MPJPE (25 joints, pelvis-centered)
        if 'body_joints_3d' in output and target_joints_3d_body is not None:
            mpjpe_body, _ = compute_mpjpe(
                output['body_joints_3d'],
                target_joints_3d_body,
                align_root=False  # Already pelvis-centered
            )
            losses['mpjpe_loss_body'] = mpjpe_body * self.loss_weight_joint_body
        
        # Loss 2: Left Hand Joint MPJPE (15 joints, wrist-local)
        if 'left_hand_joints_3d' in output and target_joints_3d_left_hand is not None:
            mpjpe_left_hand, _ = compute_mpjpe(
                output['left_hand_joints_3d'],
                target_joints_3d_left_hand,
                align_root=False  # Already wrist-local
            )
            losses['mpjpe_loss_left_hand'] = mpjpe_left_hand * self.loss_weight_joint_left_hand
        
        # Loss 3: Right Hand Joint MPJPE (15 joints, wrist-local)
        if 'right_hand_joints_3d' in output and target_joints_3d_right_hand is not None:
            mpjpe_right_hand, _ = compute_mpjpe(
                output['right_hand_joints_3d'],
                target_joints_3d_right_hand,
                align_root=False  # Already wrist-local
            )
            losses['mpjpe_loss_right_hand'] = mpjpe_right_hand * self.loss_weight_joint_right_hand
        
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
