# Copyright (c) OpenMMLab. All rights reserved.
"""
Body Rotation Network V2 for SMPLX Parameter Regression (4 Heads架构)

重构版本，支持：
1. 4个独立heads：shape, body_pose, left_hand, right_hand
2. Task tokens数量可配置
3. 所有loss权重可配置
4. 完整的SMPLX FK一致性
5. 双3D joint loss支持
6. ⭐ 6D连续旋转表示（更稳定的训练）

Reference: SMPLer-X (https://github.com/caizhongang/SMPLer-X)
"""

import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule

from ..builder import HEADS
from mmpose.utils.smplx_utils import SMPLXForwardKinematics, compute_mpjpe
from mmpose.utils.rotation_conversions import (
    rotation_6d_to_axis_angle,
    batch_rotation_6d_to_axis_angle,
    rotation_6d_loss
)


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
    Body Rotation Network V2 for SMPLX Parameter Regression (新架构)
    
    ⭐⭐⭐ 新架构：Shared MLP + 轻量化Task-Specific Heads ⭐⭐⭐
    
    参考论文设计：
    "use a shared MLP with two hidden layers of 512 units to process the tokens, 
     followed by task-specific linear heads to regress the SMPL-X parameters"
    
    架构：
    1. **Shared MLP**: 所有task tokens先通过共享的2层MLP（768→512→512）
    2. **Task-Specific Heads**: 轻量化的线性头
       - Shape Head: 512 → 10 (单层线性)
       - Global Orient Head: 512 → 32 → 3 (32维hidden缓解压缩率)
       - Body Pose Head: 512 → 63 (单层线性)
       - Left Hand Head: 512 → 45 (单层线性)
       - Right Hand Head: 512 → 45 (单层线性)
    
    优势：
    - 每个参数类型有独立的task token，避免梯度竞争
    - Shared MLP提取通用特征，减少参数量
    - 轻量化heads降低过拟合风险
    - Global orient有dedicated token + 小hidden layer，避免极端压缩
    
    Args:
        feat_dim (int): Task token特征维度. Default: 768
        hidden_dim (int): Shared MLP隐藏层维度. Default: 512
        
        # Task tokens配置（每个参数类型独立token）
        num_shape_tokens (int): Shape tokens数量. Default: 1
        num_global_orient_tokens (int): Global orient tokens数量. Default: 1 ⭐ 新增
        num_body_pose_tokens (int): Body pose tokens数量. Default: 1
        num_left_hand_tokens (int): Left hand tokens数量. Default: 1
        num_right_hand_tokens (int): Right hand tokens数量. Default: 1
        
        # SMPLX FK配置
        smplx_model_dir (str): SMPLX模型目录
        use_3d_joint_loss (bool): 是否使用3D joint loss. Default: True
        dropout (float): Dropout比例. Default: 0.1
        
        # Loss权重配置
        loss_weight_global_orient (float): Global orient loss权重. Default: 0.0
        loss_weight_body_pose (float): Body pose loss权重. Default: 1.0
        loss_weight_shape (float): Shape loss权重. Default: 0.1
        loss_weight_left_hand (float): Left hand loss权重. Default: 1.0
        loss_weight_right_hand (float): Right hand loss权重. Default: 1.0
        loss_weight_joint_* (float): 各类3D joint loss权重
    """
    
    def __init__(self,
                 feat_dim=768,
                 hidden_dim=512,
                 
                 # Task tokens配置（每个参数独立token）
                 num_shape_tokens=1,
                 num_global_orient_tokens=1,  # ⭐ 新增
                 num_body_pose_tokens=1,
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
        
        # Task tokens配置（每个参数独立token）
        self.num_shape_tokens = num_shape_tokens
        self.num_global_orient_tokens = num_global_orient_tokens  # ⭐ 新增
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
        
        # ============================================================================
        # ⭐⭐⭐ 新架构：Shared MLP + Lightweight Task-Specific Heads ⭐⭐⭐
        # ============================================================================
        # 架构原理：
        #   1. 每个参数有独立的task token（不再共享）
        #   2. 所有tokens通过同一个shared MLP提取共享特征
        #   3. 轻量化的task-specific heads进行最终回归
        # 
        # 优势：
        #   - 避免gradient competition（每个参数独立token）
        #   - 降低压缩率（shared MLP提供512维特征空间）
        #   - 参数量更少（shared processing + 单层heads）
        # ============================================================================
        
        # ============ Shared MLP (处理所有task tokens) ============
        # Input: (B, feat_dim) - 单个token的特征
        # Output: (B, hidden_dim) - 共享的高级特征
        # 作用：提取所有task共享的高级表征，减少参数量
        self.shared_mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # ============ Task-Specific Heads (轻量化) ============
        
        # Head 1: Shape Head (单层线性)
        # Input: (B, hidden_dim) → Output: (B, 10)
        self.shape_head = nn.Linear(hidden_dim, 10)
        
        # Head 2: Global Orient Head (⭐ 修改为输出6D连续表示)
        # Input: (B, hidden_dim) → 32 → Output: (B, 6)
        # 6D连续表示更稳定，避免轴角的不连续性问题
        self.global_orient_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 6)  # ⭐ 输出6维（旋转矩阵的前两列）
        )
        
        # Head 3: Body Pose Head (⭐ 修改为输出6D连续表示)
        # Input: (B, hidden_dim) → Output: (B, 126)
        # 21个关节 * 6维 = 126维
        self.body_pose_head = nn.Linear(hidden_dim, 126)  # ⭐ 21个关节的6D表示
        
        # Head 4: Left Hand Head (单层线性，保持PCA参数不变)
        # Input: (B, hidden_dim) → Output: (B, 45)
        self.left_hand_head = nn.Linear(hidden_dim, 45)
        
        # Head 5: Right Hand Head (单层线性，保持PCA参数不变)
        # Input: (B, hidden_dim) → Output: (B, 45)
        self.right_hand_head = nn.Linear(hidden_dim, 45)
        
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
        
        ⭐⭐⭐ 修改：输出6D连续旋转表示（更稳定的训练）⭐⭐⭐
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
                Token layout: [shape (1) | global_orient (1) | body_pose (1) | left_hand (1) | right_hand (1)]
        
        Returns:
            dict: Dictionary of SMPLX parameters
                - 'global_orient_6d': (B, 6) - ⭐ Global orientation的6D连续表示
                - 'global_orient': (B, 3) - Global orientation轴角（从6D转换而来，用于FK）
                - 'body_pose_6d': (B, 126) - ⭐ Body joint rotations的6D连续表示（21个关节*6维）
                - 'body_pose': (B, 63) - Body joint rotations轴角（从6D转换而来，用于FK）
                - 'shape': (B, 10) - Shape parameters (betas)
                - 'left_hand_pose': (B, 45) - Left hand pose (PCA参数)
                - 'right_hand_pose': (B, 45) - Right hand pose (PCA参数)
        """
        batch_size = fused_task_tokens.shape[0]
        
        # ============================================================================
        # Split 5 independent task tokens
        # Layout: [shape | global_orient | body_pose | left_hand | right_hand]
        # ============================================================================
        start_idx = 0
        
        # 1. Shape tokens: [0:num_shape_tokens]
        shape_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_shape_tokens, :]
        start_idx += self.num_shape_tokens
        
        # 2. Global orient tokens: [num_shape_tokens:num_shape_tokens+num_global_orient_tokens]
        global_orient_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_global_orient_tokens, :]
        start_idx += self.num_global_orient_tokens
        
        # 3. Body pose tokens
        body_pose_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_body_pose_tokens, :]
        start_idx += self.num_body_pose_tokens
        
        # 4. Left hand tokens
        left_hand_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_left_hand_tokens, :]
        start_idx += self.num_left_hand_tokens
        
        # 5. Right hand tokens
        right_hand_tokens = fused_task_tokens[:, start_idx:start_idx+self.num_right_hand_tokens, :]
        
        # ============================================================================
        # Process through shared MLP + task-specific heads
        # ============================================================================
        
        # Flatten tokens: (B, num_tokens, feat_dim) → (B, feat_dim)
        # 注意：所有tokens都是单个token (num_tokens=1)，所以squeeze即可
        shape_feat = shape_tokens.squeeze(1)  # (B, feat_dim)
        global_orient_feat = global_orient_tokens.squeeze(1)  # (B, feat_dim)
        body_pose_feat = body_pose_tokens.squeeze(1)  # (B, feat_dim)
        left_hand_feat = left_hand_tokens.squeeze(1)  # (B, feat_dim)
        right_hand_feat = right_hand_tokens.squeeze(1)  # (B, feat_dim)
        
        # Pass through shared MLP: (B, feat_dim) → (B, hidden_dim)
        shape_shared = self.shared_mlp(shape_feat)
        global_orient_shared = self.shared_mlp(global_orient_feat)
        body_pose_shared = self.shared_mlp(body_pose_feat)
        left_hand_shared = self.shared_mlp(left_hand_feat)
        right_hand_shared = self.shared_mlp(right_hand_feat)
        
        # Task-specific heads: (B, hidden_dim) → (B, output_dim)
        shape_param = self.shape_head(shape_shared)  # (B, 10)
        global_orient_6d = self.global_orient_head(global_orient_shared)  # ⭐ (B, 6) 6D表示
        body_pose_6d = self.body_pose_head(body_pose_shared)  # ⭐ (B, 126) 6D表示
        left_hand_param = self.left_hand_head(left_hand_shared)  # (B, 45)
        right_hand_param = self.right_hand_head(right_hand_shared)  # (B, 45)
        
        # ============================================================================
        # ⭐ 将6D连续表示转换为轴角表示（用于SMPLX FK）
        # 注意：此转换保持梯度连续，因此3D joint loss可以反向传播到6D参数
        # ============================================================================
        # Global orient: (B, 6) -> (B, 3)
        global_orient_axis = rotation_6d_to_axis_angle(global_orient_6d)
        
        # Body pose: (B, 126) -> (B, 63)
        # 21个关节，每个从6D (6维) 转换为轴角 (3维)
        body_pose_axis = batch_rotation_6d_to_axis_angle(body_pose_6d)
        
        # Apply tanh clipping to limit hand pose range (防止梯度爆炸)
        # 手部仍使用PCA参数，限制范围
        left_hand_param = torch.tanh(left_hand_param) * 3.0
        right_hand_param = torch.tanh(right_hand_param) * 3.0
        
        # Return dict
        return {
            # ⭐ 6D连续表示（用于计算loss）
            'global_orient_6d': global_orient_6d,  # (B, 6)
            'body_pose_6d': body_pose_6d,          # (B, 126)
            
            # 轴角表示（从6D转换而来，用于SMPLX FK）
            'global_orient': global_orient_axis,    # (B, 3)
            'body_pose': body_pose_axis,            # (B, 63)
            
            # 其他参数
            'shape': shape_param,                   # (B, 10)
            'left_hand_pose': left_hand_param,      # (B, 45)
            'right_hand_pose': right_hand_param,    # (B, 45)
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
                - global_orient_6d_loss: ⭐ MSE loss for global orientation 6D parameters
                - body_pose_6d_loss: ⭐ MSE loss for body pose 6D parameters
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
        
        # ============ SMPLX Parameter Losses（使用6D连续表示）============
        # ⭐ Global Orient Loss（6D表示）
        if 'global_orient_6d' in output and 'global_orient_6d' in target:
            global_orient_loss = rotation_6d_loss(output['global_orient_6d'], target['global_orient_6d'])
            losses['global_orient_6d_loss'] = global_orient_loss * self.loss_weight_global_orient
        
        # ⭐ Body Pose Loss（6D表示）
        if 'body_pose_6d' in output and 'body_pose_6d' in target:
            body_pose_loss = rotation_6d_loss(output['body_pose_6d'], target['body_pose_6d'])
            losses['body_pose_6d_loss'] = body_pose_loss * self.loss_weight_body_pose
        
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
