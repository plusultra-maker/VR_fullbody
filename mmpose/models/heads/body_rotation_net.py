# Copyright (c) OpenMMLab. All rights reserved.
"""
Body Rotation Network for SMPLX Parameter Regression

This module implements the body rotation regression head inspired by SMPLer-X.
It takes task tokens (shape_token, body_pose_tokens) and optionally joint coordinates
to predict SMPLX body parameters.

Key Design:
- Shape and camera parameters: Directly from single tokens via MLP
- Body pose parameters: From 18 body_pose_tokens via MLP
- Can optionally incorporate 3D joint coordinates for geometric constraints

Reference: SMPLer-X (https://github.com/caizhongang/SMPLer-X)
"""

import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule
import os

from ..builder import HEADS
from mmpose.utils.smplx_utils import SMPLXForwardKinematics, compute_mpjpe, smplx_to_joints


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
class BodyRotationNet(BaseModule):
    """
    Body Rotation Network for SMPLX Parameter Regression
    
    This head regresses SMPLX body parameters from task tokens following the
    SMPLer-X design. It uses separate pathways for different parameter types:
    - Shape: single token → MLP → 10-dim beta
    - Body Pose: 18 tokens → MLP → root_pose (3) + body_pose (63 for 21 joints)
    
    The design allows task-specific processing rather than pooling all tokens together.
    
    Args:
        feat_dim (int): Input feature dimension (task token dimension). Default: 768
        hidden_dim (int): Hidden layer dimension. Default: 512
        num_body_joints (int): Number of body joints (excluding root). Default: 21
        num_shape_params (int): Number of shape parameters (beta). Default: 10
        use_joint_coords (bool): Whether to use 3D joint coords as additional input. Default: False
        dropout (float): Dropout rate. Default: 0.1
        init_cfg (dict, optional): Initialization config.
    
    Input:
        body_pose_token: (B, 18, feat_dim) - 18 task tokens for body pose
        shape_token: (B, feat_dim) - 1 task token for shape
        body_joint_coords: (B, num_joints, 3) - Optional 3D joint coordinates
    
    Output:
        dict with keys:
            - 'root_pose': (B, 3) - Root orientation (axis-angle)
            - 'body_pose': (B, 63) - Body joint rotations (21 joints × 3)
            - 'shape': (B, 10) - Shape parameters (beta)
    
    Example:
        >>> head = BodyRotationNet(feat_dim=768)
        >>> body_pose_token = torch.randn(8, 18, 768)
        >>> shape_token = torch.randn(8, 768)
        >>> output = head(body_pose_token, shape_token)
        >>> print(output['root_pose'].shape)  # torch.Size([8, 3])
        >>> print(output['body_pose'].shape)  # torch.Size([8, 63])
        >>> print(output['shape'].shape)      # torch.Size([8, 10])
    """
    
    def __init__(self,
                 feat_dim=768,
                 hidden_dim=512,
                 num_body_joints=21,
                 num_shape_params=10,
                 use_joint_coords=False,
                 dropout=0.1,
                 smplx_model_dir=None,
                 use_3d_joint_loss=True,
                 joint_loss_weight=1.0,
                 joint_loss_type='mo2cap2',  # 新增：'mo2cap2' 或 'wholebody'
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.num_body_joints = num_body_joints
        self.num_shape_params = num_shape_params
        self.use_joint_coords = use_joint_coords
        self.use_3d_joint_loss = use_3d_joint_loss
        self.joint_loss_weight = joint_loss_weight
        self.joint_loss_type = joint_loss_type  # 新增
        
        # 验证joint_loss_type
        assert joint_loss_type in ['mo2cap2', 'wholebody'], \
            f"joint_loss_type must be 'mo2cap2' or 'wholebody', got {joint_loss_type}"
        
        # ============ Body Pose Token Processing ============
        # Project each body_pose_token from feat_dim to hidden_dim
        self.body_token_proj = make_linear_layers(
            [feat_dim, hidden_dim], 
            relu_final=False
        )
        
        # If using joint coordinates, the input will be [token_feat, joint_coord]
        # token_feat: hidden_dim, joint_coord: 3 → total: hidden_dim + 3
        pose_input_dim = hidden_dim + 3 if use_joint_coords else hidden_dim
        
        # Root pose regression: (num_joints × pose_input_dim) → 3
        self.root_pose_out = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [18 * pose_input_dim, hidden_dim, 3],
                relu_final=False
            )
        )
        
        # Body pose regression: (num_joints × pose_input_dim) → (num_body_joints × 3)
        self.body_pose_out = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [18 * pose_input_dim, hidden_dim, num_body_joints * 3],
                relu_final=False
            )
        )
        
        # ============ Shape Token Processing ============
        # Shape regression: feat_dim → num_shape_params
        self.shape_out = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [feat_dim, hidden_dim, num_shape_params],
                relu_final=False
            )
        )
        
        # ============ SMPLX Forward Kinematics (for 3D joint loss) ============
        self.smplx_fk = None
        if use_3d_joint_loss and smplx_model_dir is not None:
            if os.path.exists(smplx_model_dir):
                try:
                    # Initialize SMPLX Forward Kinematics
                    self.smplx_fk = SMPLXForwardKinematics(
                        smplx_model_dir=smplx_model_dir,
                        gender='male',  # Use 'male' since we only have SMPLX_MALE.npz and SMPLX_FEMALE.npz
                        device='cuda' if torch.cuda.is_available() else 'cpu'
                    )
                    print(f"✅ Loaded SMPLX model from {smplx_model_dir}")
                except Exception as e:
                    print(f"⚠️  Warning: Failed to load SMPLX model: {e}")
                    print(f"   3D joint loss will be disabled")
                    self.use_3d_joint_loss = False
            else:
                print(f"⚠️  Warning: SMPLX model dir not found: {smplx_model_dir}")
                print(f"   3D joint loss will be disabled")
                self.use_3d_joint_loss = False
    
    def init_weights(self):
        """Initialize weights with Xavier uniform for linear layers."""
        super().init_weights()
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, body_pose_token, shape_token, body_joint_coords=None):
        """
        Forward pass to regress SMPLX body parameters.
        
        Args:
            body_pose_token (Tensor): Body pose tokens (B, 18, feat_dim)
            shape_token (Tensor): Shape token (B, feat_dim)
            body_joint_coords (Tensor, optional): 3D joint coordinates (B, num_joints, 3)
                Used as geometric constraints. If provided, concatenated with token features.
        
        Returns:
            dict: Dictionary of SMPLX body parameters
                - 'root_pose': (B, 3) - Root orientation
                - 'body_pose': (B, 63) - Body joint rotations (21 joints × 3)
                - 'shape': (B, 10) - Shape parameters
        """
        batch_size = body_pose_token.shape[0]
        
        # ============ Shape Parameters ============
        # Simple: shape_token → MLP → beta
        shape_param = self.shape_out(shape_token)  # (B, 10)
        
        # ============ Body Pose Parameters ============
        # Step 1: Project body_pose_tokens to hidden_dim
        body_token_feat = self.body_token_proj(body_pose_token)
        # body_token_feat: (B, 18, hidden_dim)
        
        # Step 2: Optionally concatenate with joint coordinates
        if self.use_joint_coords and body_joint_coords is not None:
            # Ensure we have matching number of joints
            assert body_joint_coords.shape[1] >= 18, \
                f"Expected at least 18 joints, got {body_joint_coords.shape[1]}"
            
            # Take first 18 joints to match 18 tokens
            joint_coords_18 = body_joint_coords[:, :18, :]  # (B, 18, 3)
            
            # Concatenate token features with joint coordinates
            body_token_feat = torch.cat([body_token_feat, joint_coords_18], dim=2)
            # body_token_feat: (B, 18, hidden_dim + 3)
        
        # Step 3: Flatten tokens for MLP
        body_token_flat = body_token_feat.view(batch_size, -1)
        # body_token_flat: (B, 18 × (hidden_dim + 3)) or (B, 18 × hidden_dim)
        
        # Step 4: Predict root and body pose
        root_pose = self.root_pose_out(body_token_flat)  # (B, 3)
        body_pose = self.body_pose_out(body_token_flat)  # (B, 63)
        
        # Return as dictionary
        return {
            'root_pose': root_pose,
            'body_pose': body_pose,
            'shape': shape_param,
        }
    
    def get_loss(self, output, target, target_weight=None, 
                 target_joints_3d_mo2cap2=None, 
                 target_joints_3d_wholebody=None):
        """
        Compute loss for body parameters.
        
        Args:
            output (dict): Predicted parameters from forward()
                - 'root_pose': (B, 3)
                - 'body_pose': (B, 63)
                - 'shape': (B, 10)
            target (dict): Ground truth parameters with same keys
            target_weight (dict, optional): Loss weights for each parameter type
            target_joints_3d_mo2cap2 (Tensor, optional): GT Mo2Cap2 joints (B, 15, 3)
            target_joints_3d_wholebody (Tensor, optional): GT wholebody joints (B, 55, 3)
        
        Returns:
            dict: Loss dictionary with individual losses
        """
        losses = {}
        
        # Default weights if not provided
        if target_weight is None:
            target_weight = {
                'root_pose': 0.0,
                'body_pose': 1.0,
                'shape': 0.1,  # Lower weight for shape
            }
        
        # ============ SMPLX参数MSE Loss ============
        for key in ['root_pose', 'body_pose', 'shape']:
            if key in output and key in target:
                weight = target_weight.get(key, 1.0)
                losses[f'{key}_loss'] = weight * nn.functional.mse_loss(
                    output[key], target[key]
                )
        
        # ============ 3D Joint MPJPE Loss ============
        if self.use_3d_joint_loss and self.smplx_fk is not None:
            # 根据joint_loss_type选择使用哪个GT
            if self.joint_loss_type == 'mo2cap2' and target_joints_3d_mo2cap2 is not None:
                target_joints = target_joints_3d_mo2cap2
                extract_mo2cap2 = True
                num_joints = 15
                loss_key = 'mpjpe_loss_mo2cap2'
            elif self.joint_loss_type == 'wholebody' and target_joints_3d_wholebody is not None:
                target_joints = target_joints_3d_wholebody
                extract_mo2cap2 = False
                num_joints = 55
                loss_key = 'mpjpe_loss_wholebody'
            else:
                # 如果没有对应的GT，尝试使用另一个（兼容性）
                if target_joints_3d_mo2cap2 is not None:
                    target_joints = target_joints_3d_mo2cap2
                    extract_mo2cap2 = True
                    num_joints = 15
                    loss_key = 'mpjpe_loss_mo2cap2'
                elif target_joints_3d_wholebody is not None:
                    target_joints = target_joints_3d_wholebody
                    extract_mo2cap2 = False
                    num_joints = 55
                    loss_key = 'mpjpe_loss_wholebody'
                else:
                    target_joints = None
            
            if target_joints is not None:
                # 从预测的SMPLX参数计算3D joints
                try:
                    pred_joints_3d = smplx_to_joints(
                        smplx_params=output,
                        smplx_fk_module=self.smplx_fk,
                        extract_mo2cap2=extract_mo2cap2
                    )
                    
                    # 计算MPJPE loss
                    mpjpe, _ = compute_mpjpe(
                        pred_joints=pred_joints_3d,
                        target_joints=target_joints,
                        align_root=False  # 不对齐根关节（计算绝对位置误差）
                    )
                    
                    # 添加到loss（单位：米，与baseline保持一致）
                    # ⚠️ 不要乘以1000！保持米单位，这样loss量级与baseline一致
                    losses[loss_key] = self.joint_loss_weight * mpjpe  # 单位：米
                    
                    # 为了兼容性，也添加一个通用的mpjpe_loss key
                    losses['mpjpe_loss'] = losses[loss_key]
                    
                except Exception as e:
                    # 如果SMPLX forward失败，只打印warning，不中断训练
                    if self.training:
                        print(f"⚠️  Warning: SMPLX forward failed: {e}")
        
        # Total loss
        losses['total_loss'] = sum(losses.values())
        
        return losses
