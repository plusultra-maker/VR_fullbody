# Copyright (c) OpenMMLab. All rights reserved.
"""
Body Rotation Network V2 for SMPLX Parameter Regression (4 Heads架构)

重构版本，支持：
1. 4个独立heads：shape, body_pose, left_hand, right_hand
2. Task tokens数量可配置
3. 所有loss权重可配置
4. 完整的SMPLX FK一致性
5. 双3D joint loss支持

Reference: SMPLer-X (https://github.com/caizhongang/SMPLer-X)
"""

import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule

from ..builder import HEADS
from mmpose.utils.smplx_utils import SMPLXForwardKinematics, compute_mpjpe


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
class BodyRotationNetV2(BaseModule):
    """
    Body Rotation Network V2 for SMPLX Parameter Regression (3 Heads架构)
    
    ⭐⭐⭐ 重要修改：不预测root_pose和translation ⭐⭐⭐
    - 只预测body pose, hand poses, shape
    - FK时使用global_orient=0（与preprocessing完全一致）
    - 这确保预测的3D joints与GT在同一坐标系
    
    将fused task tokens分为3类，每类对应一个独立的regression head：
    1. Shape Head: shape_tokens → betas (10 dims)
    2. Body Pose Head: body_pose_tokens → body_pose (63) [不再预测root_pose!]
    3. Hand Heads: hand_tokens → left_hand_pose (45) + right_hand_pose (45)
    
    Args:
        feat_dim (int): Task token特征维度. Default: 768
        hidden_dim (int): 隐藏层维度. Default: 512
        
        # Task tokens配置
        num_shape_tokens (int): Shape tokens数量. Default: 1
        num_body_pose_tokens (int): Body pose tokens数量. Default: 18
        num_left_hand_tokens (int): Left hand tokens数量. Default: 1
        num_right_hand_tokens (int): Right hand tokens数量. Default: 1
        
        # SMPLX FK配置
        smplx_model_dir (str): SMPLX模型目录
        use_3d_joint_loss (bool): 是否使用3D joint loss. Default: True
        dropout (float): Dropout比例. Default: 0.1
        
        # Loss权重配置 [root_pose已移除]
        loss_weight_body_pose (float): Body pose loss权重. Default: 1.0
        loss_weight_shape (float): Shape loss权重. Default: 0.1
        loss_weight_left_hand (float): Left hand loss权重. Default: 1.0
        loss_weight_right_hand (float): Right hand loss权重. Default: 1.0
        loss_weight_joint_mo2cap2 (float): Mo2cap2 joint loss权重. Default: 1.0
        loss_weight_joint_wholebody (float): Wholebody joint loss权重. Default: 1.0
    """
    
    def __init__(self,
                 feat_dim=768,
                 hidden_dim=512,
                 
                 # Task tokens配置
                 num_shape_tokens=1,
                 num_body_pose_tokens=18,
                 num_left_hand_tokens=1,
                 num_right_hand_tokens=1,
                 
                 # SMPLX FK
                 smplx_model_dir=None,
                 use_3d_joint_loss=True,
                 dropout=0.1,
                 
                 # Loss权重配置 [root_pose已移除]
                 loss_weight_root_pose=0.0,  # 保留参数用于兼容性，但不再使用
                 loss_weight_body_pose=1.0,
                 loss_weight_shape=0.1,
                 loss_weight_left_hand=1.0,
                 loss_weight_right_hand=1.0,
                 
                 # ⭐ 新3D joint loss权重（拆分版本）
                 loss_weight_joint_body=1.0,        # Body joints (25) MPJPE loss
                 loss_weight_joint_left_hand=1.0,   # Left hand local joints (15) MPJPE loss
                 loss_weight_joint_right_hand=1.0,  # Right hand local joints (15) MPJPE loss
                 loss_weight_joint_mo2cap2=1.0,     # Mo2cap2 (15) - 保留用于baseline对比
                 loss_weight_joint_end=3.0,         # ⭐ End effector joints (4) - 脚和手腕高权重
                 
                 # 已弃用的loss权重（保留用于兼容性）
                 loss_weight_joint_wholebody=0.0,   # Wholebody (55) - 已弃用,
                 
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        
        # Task tokens配置
        self.num_shape_tokens = num_shape_tokens
        self.num_body_pose_tokens = num_body_pose_tokens
        self.num_left_hand_tokens = num_left_hand_tokens
        self.num_right_hand_tokens = num_right_hand_tokens
        
        # Loss权重 [⭐ 恢复global_orient loss权重]
        self.loss_weight_global_orient = loss_weight_root_pose  # 复用root_pose参数名以保持兼容性
        self.loss_weight_body_pose = loss_weight_body_pose
        self.loss_weight_shape = loss_weight_shape
        self.loss_weight_left_hand = loss_weight_left_hand
        self.loss_weight_right_hand = loss_weight_right_hand
        
        # ⭐ 新3D joint loss权重（拆分版本）
        self.loss_weight_joint_body = loss_weight_joint_body
        self.loss_weight_joint_left_hand = loss_weight_joint_left_hand
        self.loss_weight_joint_right_hand = loss_weight_joint_right_hand
        self.loss_weight_joint_mo2cap2 = loss_weight_joint_mo2cap2
        self.loss_weight_joint_end = loss_weight_joint_end  # ⭐ 末端关节（脚和手腕）
        
        self.use_3d_joint_loss = use_3d_joint_loss
        
                # ============ Head 1: Shape Head ============
        # Input: (B, num_shape_tokens, feat_dim) → flatten → (B, num_shape_tokens * feat_dim)
        # Output: (B, 10) betas
        self.shape_head = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [num_shape_tokens * feat_dim, hidden_dim, 10],
                relu_final=False
            )
        )
        
        # ============ Head 2: Global Orient Head ============
        # ⭐ 新增：预测global_orient (3 dims)，与body_pose共享body task token
        # Input: (B, num_body_pose_tokens, feat_dim) → flatten
        # Output: (B, 3) global_orient
        # ⚠️ 使用更小的hidden_dim避免过度压缩（768→64->3）
        self.global_orient_head = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [num_body_pose_tokens * feat_dim, 64, 3],  # 512变为64
                relu_final=False
            )
        )
        
        # ============ Head 3: Body Pose Head ============
        # ⭐⭐⭐ 简化版本：与其他heads一致的架构 ⭐⭐⭐
        # 修改原因：18个tokens导致维度过高 (13824 dims)，训练容易崩溃
        # 新架构：1个token → 直接MLP，与shape/hand heads一致
        # Input: (B, num_body_pose_tokens, feat_dim) → flatten → (B, num_body_pose_tokens * feat_dim)
        # Output: (B, 63) body_pose only
        self.body_pose_head = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [num_body_pose_tokens * feat_dim, hidden_dim, 63],
                relu_final=False
            )
        )
        
        # ============ Head 3: Left Hand Head ============
        # Input: (B, num_left_hand_tokens, feat_dim) → flatten
        # Output: (B, 45) left_hand_pose
        self.left_hand_head = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [num_left_hand_tokens * feat_dim, hidden_dim, 45],
                relu_final=False
            )
        )
        
        # ============ Head 4: Right Hand Head ============
        # Input: (B, num_right_hand_tokens, feat_dim) → flatten
        # Output: (B, 45) right_hand_pose
        self.right_hand_head = nn.Sequential(
            nn.Dropout(dropout),
            make_linear_layers(
                [num_right_hand_tokens * feat_dim, hidden_dim, 45],
                relu_final=False
            )
        )
        
        # ============ SMPLX Forward Kinematics (for 3D joint loss) ============
        self.smplx_fk = None
        if use_3d_joint_loss and smplx_model_dir is not None:
            try:
                self.smplx_fk = SMPLXForwardKinematics(
                    smplx_model_dir=smplx_model_dir,
                    gender='male',  # 使用male模型（与preprocessing一致）
                    device='cuda'
                )
                print("✅ SMPLX FK initialized successfully")
            except Exception as e:
                print(f"Warning: Failed to initialize SMPLX FK: {e}")
                self.smplx_fk = None
    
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
        Forward pass to regress SMPLX parameters from fused task tokens.
        
        ⭐⭐⭐ 修改：恢复global_orient预测 ⭐⭐⭐
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
                Token layout: [shape (1) | body_pose (1) | left_hand (1) | right_hand (1)]
        
        Returns:
            dict: Dictionary of SMPLX parameters [⭐ 恢复global_orient]
                - 'global_orient': (B, 3) - Global orientation (Y-axis rotation主要)
                - 'body_pose': (B, 63) - Body joint rotations
                - 'shape': (B, 10) - Shape parameters (betas)
                - 'left_hand_pose': (B, 45) - Left hand pose
                - 'right_hand_pose': (B, 45) - Right hand pose
        """
        batch_size = fused_task_tokens.shape[0]
        
        # Split task tokens按照layout
        start_idx = 0
        
        # 1. Shape tokens: [0:num_shape_tokens]
        shape_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_shape_tokens, :]
        start_idx += self.num_shape_tokens
        
        # 2. Body pose tokens: [num_shape_tokens:num_shape_tokens+num_body_pose_tokens]
        # ⭐ 这些tokens同时用于global_orient和body_pose预测
        body_pose_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_body_pose_tokens, :]
        start_idx += self.num_body_pose_tokens
        
        # 3. Left hand tokens
        left_hand_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_left_hand_tokens, :]
        start_idx += self.num_left_hand_tokens
        
        # 4. Right hand tokens
        right_hand_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_right_hand_tokens, :]
        
        # ============ Regression Heads ============
        # Head 1: Shape
        shape_input = shape_tokens.view(batch_size, -1)  # (B, num_shape_tokens * feat_dim)
        shape_param = self.shape_head(shape_input)  # (B, 10)
        
        # Head 2: Global Orient (⭐ 新增)
        body_input = body_pose_tokens.view(batch_size, -1)  # (B, num_body_pose_tokens * feat_dim)
        
        global_orient_param = self.global_orient_head(body_input)  # (B, 3)
        
        # ⚠️ 重要：限制global_orient的输出范围，避免梯度爆炸
        # 使用tanh将输出限制在[-π, π]范围内
        global_orient_param = torch.tanh(global_orient_param) * 3.14159
        
        # Head 3: Body Pose (与global_orient共享body_input)
        body_pose_param = self.body_pose_head(body_input)  # (B, 63)
        
        # ⚠️ 同样限制body_pose的输出范围
        body_pose_param = torch.tanh(body_pose_param) * 3.14159
        
        # Head 4: Left Hand
        left_hand_input = left_hand_tokens.view(batch_size, -1)
        left_hand_param = self.left_hand_head(left_hand_input)  # (B, 45)
        left_hand_param = torch.tanh(left_hand_param) * 3.14159  # 限制范围
        
        # Head 5: Right Hand
        right_hand_input = right_hand_tokens.view(batch_size, -1)
        right_hand_param = self.right_hand_head(right_hand_input)  # (B, 45)
        right_hand_param = torch.tanh(right_hand_param) * 3.14159  # 限制范围
        
        # Return dict
        return {
            'global_orient': global_orient_param,  # ⭐ 新增
            'body_pose': body_pose_param,
            'shape': shape_param,
            'left_hand_pose': left_hand_param,
            'right_hand_pose': right_hand_param,
        }
        
        # Head 2: Body Pose [简化版本，与其他heads一致]
        body_input = body_pose_tokens.view(batch_size, -1)  # (B, num_body_pose_tokens * feat_dim)
        body_pose = self.body_pose_head(body_input)  # (B, 63)
        
        # Head 3: Left Hand
        left_hand_input = left_hand_tokens.view(batch_size, -1)  # (B, num_left_hand_tokens * feat_dim)
        left_hand_pose = self.left_hand_head(left_hand_input)  # (B, 45)
        
        # Head 4: Right Hand
        right_hand_input = right_hand_tokens.view(batch_size, -1)  # (B, num_right_hand_tokens * feat_dim)
        right_hand_pose = self.right_hand_head(right_hand_input)  # (B, 45)
        
        # Return as dictionary [root_pose removed!]
        return {
            # 'root_pose': removed!
            'body_pose': body_pose,        # (B, 63)
            'shape': shape_param,          # (B, 10) - betas
            'left_hand_pose': left_hand_pose,   # (B, 45)
            'right_hand_pose': right_hand_pose,  # (B, 45)
        }
    
    def get_loss(self, output, target, target_weight=None, 
                 target_joints_3d_mo2cap2=None, 
                 target_joints_3d_body=None,
                 target_joints_3d_left_hand=None,
                 target_joints_3d_right_hand=None,
                 target_joints_3d_wholebody=None):
        """
        Calculate loss for SMPLX parameters and 3D joints.
        
        ⭐⭐⭐ 新版：使用三部分joint representation（body + left_hand + right_hand） ⭐⭐⭐
        
        Args:
            output (dict): Predicted SMPLX parameters from forward()
            target (dict): Ground truth SMPLX parameters
            target_weight (dict, optional): Per-parameter loss weights (deprecated, use config weights)
            target_joints_3d_mo2cap2 (Tensor, optional): GT mo2cap2 joints (B, 15, 3) - baseline comparison
            target_joints_3d_body (Tensor, optional): GT body joints (B, 25, 3) - pelvis-centered
            target_joints_3d_left_hand (Tensor, optional): GT left hand joints (B, 15, 3) - wrist-local
            target_joints_3d_right_hand (Tensor, optional): GT right hand joints (B, 15, 3) - wrist-local
            target_joints_3d_wholebody (Tensor, optional): GT wholebody joints (B, 55, 3) - for compatibility
        
        Returns:
            dict: Dictionary of losses
                - global_orient_loss: L1 loss for global orientation parameters
                - body_pose_loss: L1 loss for body pose parameters
                - shape_loss: L1 loss for shape
                - left_hand_pose_loss: L1 loss for left hand parameters
                - right_hand_pose_loss: L1 loss for right hand parameters
                - mpjpe_loss_body: MPJPE loss for body joints (25)
                - mpjpe_loss_end: ⭐ MPJPE loss for end effector joints (4: 脚和手腕)
                - mpjpe_loss_left_hand: MPJPE loss for left hand joints (15, wrist-local)
                - mpjpe_loss_right_hand: MPJPE loss for right hand joints (15, wrist-local)
                - mpjpe_loss_mo2cap2: MPJPE loss for mo2cap2 joints (15) - baseline
                - mpjpe_loss_wholebody: MPJPE loss for wholebody joints (55) - deprecated
        """
        losses = {}
        
        # ============ SMPLX Parameter Losses ============
        # ⭐ Global Orient Loss (新增)
        if 'global_orient' in output and 'global_orient' in target:
            global_orient_loss = nn.functional.l1_loss(output['global_orient'], target['global_orient'])
            losses['global_orient_loss'] = global_orient_loss * self.loss_weight_global_orient
        
        # 1. Body Pose Loss
        if 'body_pose' in output and 'body_pose' in target:
            body_pose_loss = nn.functional.l1_loss(output['body_pose'], target['body_pose'])
            losses['body_pose_loss'] = body_pose_loss * self.loss_weight_body_pose
        
        # 2. Shape Loss (betas)
        if 'shape' in output and 'shape' in target:
            shape_loss = nn.functional.l1_loss(output['shape'], target['shape'])
            losses['shape_loss'] = shape_loss * self.loss_weight_shape
        elif 'shape' in output and 'betas' in target:
            shape_loss = nn.functional.l1_loss(output['shape'], target['betas'])
            losses['shape_loss'] = shape_loss * self.loss_weight_shape
        
        # 3. Left Hand Pose Loss
        if 'left_hand_pose' in output and 'left_hand_pose' in target:
            left_hand_loss = nn.functional.l1_loss(output['left_hand_pose'], target['left_hand_pose'])
            losses['left_hand_pose_loss'] = left_hand_loss * self.loss_weight_left_hand
        
        # 4. Right Hand Pose Loss
        if 'right_hand_pose' in output and 'right_hand_pose' in target:
            right_hand_loss = nn.functional.l1_loss(output['right_hand_pose'], target['right_hand_pose'])
            losses['right_hand_pose_loss'] = right_hand_loss * self.loss_weight_right_hand
        
        # ============ 3D Joint Losses (New Three-Part Representation) ============
        # ⭐ 始终计算3D joint loss用于记录，无论权重是否为0
        if self.use_3d_joint_loss and self.smplx_fk is not None:
            try:
                # ⭐⭐⭐ 关键修改：FK使用预测的global_orient ⭐⭐⭐
                # 现在GT中包含真实的global_orient，所以预测和GT的3D joints都在相同坐标系
                batch_size = output['body_pose'].shape[0]
                device = output['body_pose'].device
                
                smplx_params_full = {
                    'body_pose': output['body_pose'],         # (B, 63)
                    'global_orient': output.get('global_orient', torch.zeros(batch_size, 3, device=device)),  # ⭐ 使用预测值！
                    'betas': output['shape'],                  # (B, 10)
                    # 以下参数对body和hand joints没有影响，补0即可
                    'transl': torch.zeros(batch_size, 3, device=device),       # 仍为0（不预测transl）
                    'jaw_pose': torch.zeros(batch_size, 3, device=device),     # (B, 3)
                    'left_eye_pose': torch.zeros(batch_size, 3, device=device),  # (B, 3)
                    'right_eye_pose': torch.zeros(batch_size, 3, device=device), # (B, 3)
                    'left_hand_pose': output['left_hand_pose'],   # (B, 45)
                    'right_hand_pose': output['right_hand_pose'],  # (B, 45)
                }
                
                # SMPLX FK: pred params → pred joints (B, 127, 3)
                # ⭐ 使用预测的global_orient，与GT一致
                pred_joints_3d = self.smplx_fk(
                    body_pose=smplx_params_full['body_pose'],
                    global_orient=smplx_params_full['global_orient'],  # ⭐ 使用预测值！
                    betas=smplx_params_full['betas'],
                    left_hand_pose=smplx_params_full['left_hand_pose'],
                    right_hand_pose=smplx_params_full['right_hand_pose'],
                    # transl 不需要传入，forward()内部会自动设为0
                )
                
                # ⭐⭐⭐ NEW: Extract body and hand joints using three-part representation ⭐⭐⭐
                from mmpose.utils.smplx_utils import (
                    extract_body_joints,
                    extract_left_hand_local_joints,
                    extract_right_hand_local_joints
                )
                
                # Extract predicted joints from SMPLX FK output (B, 127, 3)
                pred_joints_body = extract_body_joints(pred_joints_3d)  # (B, 25, 3)
                pred_joints_left_hand = extract_left_hand_local_joints(pred_joints_3d)  # (B, 15, 3)
                pred_joints_right_hand = extract_right_hand_local_joints(pred_joints_3d)  # (B, 15, 3)
                
                # Loss 1: Body MPJPE (25 joints, pelvis-centered)
                # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
                if target_joints_3d_body is not None:
                    mpjpe_body, _ = compute_mpjpe(
                        pred_joints_body,
                        target_joints_3d_body,
                        align_root=False  # Already pelvis-centered
                    )
                    losses['mpjpe_loss_body'] = mpjpe_body * self.loss_weight_joint_body
                
                # ⭐⭐⭐ NEW: End Effector MPJPE Loss (4 joints: 脚和手腕) ⭐⭐⭐
                # 从body joints (25)中选择索引(10,11,20,21)：左右脚、左右手腕
                # 目的：着重优化末端关节的准确性，尤其是脚步定位
                if target_joints_3d_body is not None:
                    # 末端关节索引：[10:左脚, 11:右脚, 20:左手腕, 21:右手腕]
                    end_joint_indices = [10, 11, 20, 21]
                    pred_joints_end = pred_joints_body[:, end_joint_indices, :]  # (B, 4, 3)
                    target_joints_end = target_joints_3d_body[:, end_joint_indices, :]  # (B, 4, 3)
                    
                    mpjpe_end, _ = compute_mpjpe(
                        pred_joints_end,
                        target_joints_end,
                        align_root=False  # Already pelvis-centered
                    )
                    losses['mpjpe_loss_end'] = mpjpe_end * self.loss_weight_joint_end
                
                # Loss 2: Left Hand MPJPE (15 joints, wrist-local)
                # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
                if target_joints_3d_left_hand is not None:
                    mpjpe_left_hand, _ = compute_mpjpe(
                        pred_joints_left_hand,
                        target_joints_3d_left_hand,
                        align_root=False  # Already wrist-local
                    )
                    losses['mpjpe_loss_left_hand'] = mpjpe_left_hand * self.loss_weight_joint_left_hand
                
                # Loss 3: Right Hand MPJPE (15 joints, wrist-local)
                # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
                if target_joints_3d_right_hand is not None:
                    mpjpe_right_hand, _ = compute_mpjpe(
                        pred_joints_right_hand,
                        target_joints_3d_right_hand,
                        align_root=False  # Already wrist-local
                    )
                    losses['mpjpe_loss_right_hand'] = mpjpe_right_hand * self.loss_weight_joint_right_hand
                
                # Loss 4: Mo2Cap2 MPJPE (15 joints) - Baseline comparison
                # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
                if target_joints_3d_mo2cap2 is not None:
                    pred_joints_mo2cap2 = self.smplx_fk.extract_mo2cap2_joints(pred_joints_3d)
                    mpjpe_mo2cap2, _ = compute_mpjpe(
                        pred_joints_mo2cap2, 
                        target_joints_3d_mo2cap2,
                        align_root=False
                    )
                    # 权重为0时loss也会被记录，但不参与反向传播
                    losses['mpjpe_loss_mo2cap2'] = mpjpe_mo2cap2 * self.loss_weight_joint_mo2cap2
                
                # Loss 5: Wholebody MPJPE (55 joints) - For compatibility
                # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
                if target_joints_3d_wholebody is not None:
                    pred_joints_wholebody = self.smplx_fk.extract_wholebody_joints(pred_joints_3d)
                    mpjpe_wholebody, _ = compute_mpjpe(
                        pred_joints_wholebody,
                        target_joints_3d_wholebody,
                        align_root=False
                    )
                    # 权重为0时loss也会被记录，但不参与反向传播
                    losses['mpjpe_loss_wholebody'] = mpjpe_wholebody * self.loss_weight_joint_wholebody
                    
            except Exception as e:
                print(f"Warning: Failed to compute 3D joint loss: {e}")
        
        return losses
    
    def forward_train(self, fused_task_tokens, target, target_weight=None,
                     target_joints_3d_mo2cap2=None,
                     target_joints_3d_body=None,
                     target_joints_3d_left_hand=None,
                     target_joints_3d_right_hand=None,
                     target_joints_3d_wholebody=None):
        """
        Forward pass for training with loss calculation.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
            target (dict): Ground truth SMPLX parameters
            target_weight (dict, optional): Deprecated
            target_joints_3d_mo2cap2 (Tensor, optional): GT mo2cap2 joints (15, 3)
            target_joints_3d_body (Tensor, optional): GT body joints (25, 3)
            target_joints_3d_left_hand (Tensor, optional): GT left hand joints (15, 3)
            target_joints_3d_right_hand (Tensor, optional): GT right hand joints (15, 3)
            target_joints_3d_wholebody (Tensor, optional): GT wholebody joints (55, 3)
        
        Returns:
            tuple: (output, losses)
        """
        output = self.forward(fused_task_tokens)
        losses = self.get_loss(
            output, target, target_weight,
            target_joints_3d_mo2cap2=target_joints_3d_mo2cap2,
            target_joints_3d_body=target_joints_3d_body,
            target_joints_3d_left_hand=target_joints_3d_left_hand,
            target_joints_3d_right_hand=target_joints_3d_right_hand,
            target_joints_3d_wholebody=target_joints_3d_wholebody
        )
        return output, losses
    
    def forward_test(self, fused_task_tokens):
        """Forward pass for testing/inference."""
        return self.forward(fused_task_tokens)
