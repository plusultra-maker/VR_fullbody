# Copyright (c) OpenMMLab. All rights reserved.
"""
Dual-View Pose Estimator for Egocentric Full-Body Motion Capture

This detector integrates POV (egocentric) and 3rd person views through a dual-stream
architecture with cross-view fusion. It predicts SMPLX body model parameters for
accurate full-body pose and shape estimation.

Architecture Pipeline:
1. POV Stream: POV image → UndistortViT → ego tokens
2. 3rd Stream: 3rd image → ViTWithTaskTokens → 3rd tokens + task tokens
3. Fusion: [ego, 3rd, task tokens] → CrossViewFusion → fused task tokens
4. Regression: fused task tokens → SMPLXRegressionHead → SMPLX parameters
"""

import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict

from mmpose.core.evaluation import pose_pck_accuracy
from ..builder import POSENETS, build_backbone, build_neck, build_head
from .base import BasePose


@POSENETS.register_module()
class DualViewPose(BasePose):
    """
    Dual-View Pose Estimator
    
    Integrates egocentric (POV) and third-person views to estimate full-body pose.
    The POV stream uses fisheye-corrected ViT, while the 3rd stream uses standard
    ViT with task tokens. Cross-view fusion aggregates complementary information.
    
    Args:
        pov_backbone (dict): Config for POV backbone (UndistortViT)
        third_backbone (dict): Config for 3rd view backbone (VisionTransformerWithTaskTokens)
        fusion_neck (dict): Config for cross-view fusion module (CrossViewFusion)
        smplx_head (dict): Config for SMPLX regression head (SMPLXRegressionHead)
        train_cfg (dict, optional): Training configuration
        test_cfg (dict, optional): Testing configuration
        pretrained (str, optional): Path to pretrained weights
        init_cfg (dict, optional): Initialization configuration
    
    Example Config:
        >>> model = dict(
        >>>     type='DualViewPose',
        >>>     pov_backbone=dict(
        >>>         type='UndistortViT',
        >>>         img_size=(256, 256),
        >>>         patch_size=16,
        >>>         embed_dim=768,
        >>>         depth=12,
        >>>         num_heads=12,
        >>>         fisheye2sphere_configs=dict(...)
        >>>     ),
        >>>     third_backbone=dict(
        >>>         type='VisionTransformerWithTaskTokens',
        >>>         img_size=(256, 256),
        >>>         patch_size=16,
        >>>         embed_dim=768,
        >>>         depth=12,
        >>>         num_heads=12,
        >>>         num_task_tokens=6,
        >>>     ),
        >>>     fusion_neck=dict(
        >>>         type='CrossViewFusion',
        >>>         embed_dim=768,
        >>>         num_layers=3,
        >>>         num_heads=12,
        >>>     ),
        >>>     smplx_head=dict(
        >>>         type='SMPLXRegressionHead',
        >>>         input_dim=768,
        >>>         hidden_dim=1024,
        >>>         output_dim=169,
        >>>     ),
        >>> )
    """
    
    def __init__(self,
                 pov_backbone,
                 third_backbone,
                 fusion_neck,
                 smplx_head,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 task_tokens_cfg=None,  # ✅ NEW: Accept task_tokens_cfg (但不使用,只是为了兼容config)
                 init_cfg=None):
        super().__init__()
        
        # Build dual-stream backbones
        self.pov_backbone = build_backbone(pov_backbone)
        self.third_backbone = build_backbone(third_backbone)
        
        # Build fusion module
        self.fusion_neck = build_neck(fusion_neck)
        
        # Build regression head
        self.smplx_head = build_head(smplx_head)
        
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        
        self.init_weights(pretrained=pretrained)
    
    def init_weights(self, pretrained=None):
        """Initialize model weights.
        
        Args:
            pretrained (str, optional): Path to pretrained checkpoint.
                Can be a dict with separate paths for each backbone.
        """
        # Initialize POV backbone (UndistortViT)
        if isinstance(pretrained, dict) and 'pov_backbone' in pretrained:
            self.pov_backbone.init_weights(pretrained['pov_backbone'])
        else:
            self.pov_backbone.init_weights(pretrained)
        
        # Initialize 3rd backbone (can use ImageNet pretrained ViT)
        if isinstance(pretrained, dict) and 'third_backbone' in pretrained:
            self.third_backbone.init_weights(pretrained['third_backbone'])
        else:
            self.third_backbone.init_weights(None)  # Random init for task tokens
        
        # Fusion and head use default initialization
        if hasattr(self.fusion_neck, 'init_weights'):
            self.fusion_neck.init_weights()
        if hasattr(self.smplx_head, 'init_weights'):
            self.smplx_head.init_weights()
    
    @property
    def with_neck(self):
        """Check if model has fusion neck."""
        return hasattr(self, 'fusion_neck') and self.fusion_neck is not None
    
    @property
    def with_head(self):
        """Check if model has regression head."""
        return hasattr(self, 'smplx_head') and self.smplx_head is not None
    
    def forward(self, pov_img, third_img, target=None, target_weight=None,
                img_metas=None, return_loss=True, **kwargs):
        """
        Forward function.
        
        Args:
            pov_img (Tensor): POV fisheye images (B, 3, H, W)
            third_img (Tensor): 3rd person images (B, 3, H, W)
            target (dict, optional): Ground truth SMPLX parameters for training
            target_weight (dict, optional): Loss weights for each parameter
            img_metas (list[dict], optional): Image metadata
            return_loss (bool): Whether to return losses. Default: True
        
        Returns:
            dict: If return_loss=True, returns losses. Otherwise returns predictions.
        """
        if return_loss:
            return self.forward_train(pov_img, third_img, target, 
                                     target_weight, img_metas, **kwargs)
        else:
            return self.forward_test(pov_img, third_img, img_metas, **kwargs)
    
    def forward_train(self, pov_img, third_img, target, target_weight=None,
                     img_metas=None, **kwargs):
        """
        Forward pass for training.
        
        Args:
            pov_img (Tensor): POV fisheye images (B, 3, H, W)
            third_img (Tensor): 3rd person images (B, 3, H, W)
            target (dict): Ground truth SMPLX parameters
            target_weight (dict, optional): Loss weights
            img_metas (list[dict], optional): Image metadata
        
        Returns:
            dict: Dictionary of losses
        """
        # 1. Extract features from POV stream
        # UndistortViT: (B, 3, 256, 256) → (B, N_patches, 768)
        pov_features = self.pov_backbone(pov_img)
        
        # Handle different output formats from UndistortViT
        if isinstance(pov_features, tuple):
            pov_features = pov_features[0]
        
        # Reshape if needed: (B, D, H, W) → (B, N, D)
        if len(pov_features.shape) == 4:
            B, D, H, W = pov_features.shape
            pov_features = pov_features.flatten(2).transpose(1, 2)  # (B, H*W, D)
        
        # 2. Extract features from 3rd stream
        # VisionTransformerWithTaskTokens: (B, 3, 256, 256) → 
        #   image_tokens: (B, N_patches, 768), task_tokens: (B, N_task, 768)
        third_features, task_tokens = self.third_backbone(third_img)
        
        # 3. Task token layout (BodyRotationNetV2 - 4 heads架构)
        # [shape (1) | body_pose (1) | left_hand (1) | right_hand (1)]
        # Total: 4 task tokens
        # 注释掉旧的split逻辑，现在直接传入整个fused_task_tokens
        
        # 4. Cross-view fusion
        # Input: ego tokens, 3rd tokens, task tokens
        # Output: fused task tokens (B, N_task, 768)
        fused_task_tokens = self.fusion_neck(pov_features, third_features, task_tokens)
        
        # 5. Regress SMPLX parameters using BodyRotationNetV2
        # BodyRotationNetV2内部会自动split fused_task_tokens
        # Input: fused_task_tokens (B, 4, 768)
        # Output: dict with keys 'root_pose', 'body_pose', 'shape', 'left_hand_pose', 'right_hand_pose'
        output = self.smplx_head(fused_task_tokens)
        
        # 6. Extract GT 3D joints from img_metas (if available)
        target_joints_3d_mo2cap2 = None
        target_joints_3d_body = None
        target_joints_3d_left_hand = None
        target_joints_3d_right_hand = None
        target_joints_3d_wholebody = None  # 保留兼容性
        
        if img_metas is not None:
            # Handle DataContainer wrapping (validation phase uses DataContainer)
            if hasattr(img_metas, 'data'):
                img_metas = img_metas.data
            
            # Extract mo2cap2 joints (15 body joints, for baseline comparison)
            if isinstance(img_metas, list) and len(img_metas) > 0:
                if 'mo2cap2_local_joints' in img_metas[0]:
                    mo2cap2_list = [meta['mo2cap2_local_joints'] for meta in img_metas]
                    target_joints_3d_mo2cap2 = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in mo2cap2_list
                    ]).to(pov_img.device)  # (B, 15, 3)
                
                # ⭐ 提取新的拆分关节GT
                if 'smplx_body_joints' in img_metas[0]:
                    body_list = [meta['smplx_body_joints'] for meta in img_metas]
                    target_joints_3d_body = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in body_list
                    ]).to(pov_img.device)  # (B, 25, 3)
                
                if 'left_hand_local_joints' in img_metas[0]:
                    left_hand_list = [meta['left_hand_local_joints'] for meta in img_metas]
                    target_joints_3d_left_hand = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in left_hand_list
                    ]).to(pov_img.device)  # (B, 15, 3)
                
                if 'right_hand_local_joints' in img_metas[0]:
                    right_hand_list = [meta['right_hand_local_joints'] for meta in img_metas]
                    target_joints_3d_right_hand = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in right_hand_list
                    ]).to(pov_img.device)  # (B, 15, 3)
                
                # 保留wholebody（兼容性）
                if 'wholebody_local_joints' in img_metas[0]:
                    wholebody_list = [meta['wholebody_local_joints'] for meta in img_metas]
                    target_joints_3d_wholebody = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in wholebody_list
                    ]).to(pov_img.device)  # (B, 55, 3)
                
                # ⭐⭐⭐ 提取6D连续旋转表示GT ⭐⭐⭐
                if 'global_orient_6d' in img_metas[0]:
                    global_orient_6d_list = [meta['global_orient_6d'] for meta in img_metas]
                    target['global_orient_6d'] = torch.stack([
                        torch.from_numpy(g).float() if isinstance(g, np.ndarray) else g
                        for g in global_orient_6d_list
                    ]).to(pov_img.device)  # (B, 6)
                
                if 'body_pose_6d' in img_metas[0]:
                    body_pose_6d_list = [meta['body_pose_6d'] for meta in img_metas]
                    target['body_pose_6d'] = torch.stack([
                        torch.from_numpy(b).float() if isinstance(b, np.ndarray) else b
                        for b in body_pose_6d_list
                    ]).to(pov_img.device)  # (B, 126)
            try:
                # ⭐⭐⭐ 关键修复：正确处理DataContainer的嵌套list结构 ⭐⭐⭐
                from mmcv.parallel import DataContainer
                if isinstance(img_metas, DataContainer):
                    img_metas = img_metas.data
                
                # DataContainer在collate时会创建嵌套list: [[meta1, meta2, ...]]
                # 需要展平成 [meta1, meta2, ...]
                if isinstance(img_metas, list) and len(img_metas) > 0:
                    if isinstance(img_metas[0], list):
                        img_metas = img_metas[0]  # 展平一层
                
                # 提取mo2cap2_local_joints (15关节，body-only)
                joints_mo2cap2_list = []
                for meta in img_metas:
                    if isinstance(meta, dict) and 'mo2cap2_local_joints' in meta:
                        joints = meta['mo2cap2_local_joints']
                        # 确保是tensor
                        if not isinstance(joints, torch.Tensor):
                            joints = torch.tensor(joints, dtype=torch.float32)
                        joints_mo2cap2_list.append(joints)
                
                if len(joints_mo2cap2_list) > 0:
                    target_joints_3d_mo2cap2 = torch.stack(joints_mo2cap2_list).to(pov_img.device)
                    # target_joints_3d_mo2cap2: (B, 15, 3)
                    
                # 提取wholebody_local_joints (55关节，body+hands)
                joints_wholebody_list = []
                for meta in img_metas:
                    if isinstance(meta, dict) and 'wholebody_local_joints' in meta:
                        joints = meta['wholebody_local_joints']
                        # 确保是tensor
                        if not isinstance(joints, torch.Tensor):
                            joints = torch.tensor(joints, dtype=torch.float32)
                        joints_wholebody_list.append(joints)
                
                if len(joints_wholebody_list) > 0:
                    target_joints_3d_wholebody = torch.stack(joints_wholebody_list).to(pov_img.device)
                    # target_joints_3d_wholebody: (B, 55, 3)
                    
            except Exception as e:
                # 如果提取失败，打印错误信息但不中断训练
                print(f"[WARNING] Failed to extract target joints from img_metas: {e}")
                import traceback
                traceback.print_exc()
        
        # 8. Compute losses (包括SMPLX参数loss和3D joint loss)
        losses = self.smplx_head.get_loss(
            output, 
            target, 
            target_weight,
            target_joints_3d_mo2cap2=target_joints_3d_mo2cap2,      # Mo2Cap2 15关节（baseline对比）
            target_joints_3d_body=target_joints_3d_body,            # ⭐ Body 25关节
            target_joints_3d_left_hand=target_joints_3d_left_hand,  # ⭐ 左手15关节（local）
            target_joints_3d_right_hand=target_joints_3d_right_hand,# ⭐ 右手15关节（local）
            target_joints_3d_wholebody=target_joints_3d_wholebody,  # 已弃用（保留兼容性）
        )
        
        # 9. Add any additional losses if needed
        if self.train_cfg is not None:
            # Add custom losses here if specified in train_cfg
            pass
        
        return losses
    
    def forward_test(self, pov_img, third_img, img_metas=None, **kwargs):
        """
        Forward pass for testing/inference.
        
        Args:
            pov_img (Tensor): POV fisheye images (B, 3, H, W)
            third_img (Tensor): 3rd person images (B, 3, H, W)
            img_metas (list[dict], optional): Image metadata
        
        Returns:
            dict: Prediction results
                - smplx_params: dict of predicted SMPLX parameters
                - pov_image_paths: list of POV image paths
                - third_image_paths: list of 3rd image paths
                - keypoints_3d: predicted 3D joints (mo2cap2 15 joints)
                - keypoints_3d_gt: ground truth 3D joints
                - smplx_params_gt: ground truth SMPLX parameters
        """
        batch_size = pov_img.shape[0]
        
        # 1. POV stream
        pov_features = self.pov_backbone(pov_img)
        if isinstance(pov_features, tuple):
            pov_features = pov_features[0]
        if len(pov_features.shape) == 4:
            B, D, H, W = pov_features.shape
            pov_features = pov_features.flatten(2).transpose(1, 2)
        
        # 2. 3rd stream with task tokens
        third_features, task_tokens = self.third_backbone(third_img)
        
        # 3. Cross-view Fusion
        # BodyRotationNetV2不需要预先split，直接传入整个fused_task_tokens
        fused_task_tokens = self.fusion_neck(pov_features, third_features, task_tokens)
        
        # 4. Regression (BodyRotationNetV2内部会自动split)
        smplx_params = self.smplx_head(fused_task_tokens)
        
        # 7. Compute 3D joints from SMPLX params for evaluation
        # ⭐ 输出新的拆分关节：mo2cap2, body, left_hand, right_hand
        pred_joints_3d_mo2cap2 = None
        pred_joints_3d_body = None
        pred_joints_3d_left_hand = None
        pred_joints_3d_right_hand = None
        pred_joints_3d_wholebody = None  # 保留兼容性
        
        gt_joints_3d_mo2cap2 = None
        gt_joints_3d_body = None
        gt_joints_3d_left_hand = None
        gt_joints_3d_right_hand = None
        gt_joints_3d_wholebody = None  # 保留兼容性
        gt_smplx_params = None
        
        if hasattr(self.smplx_head, 'smplx_fk') and self.smplx_head.smplx_fk is not None:
            try:
                from mmpose.utils.smplx_utils import (
                    extract_body_joints, 
                    extract_left_hand_local_joints, 
                    extract_right_hand_local_joints
                )
                
                # ⭐⭐⭐ 关键修改：使用预测的global_orient ⭐⭐⭐
                # Compute full SMPLX joints (B, 127, 3)
                batch_size = smplx_params['body_pose'].shape[0]
                device = smplx_params['body_pose'].device
                
                # 构建完整SMPLX参数用于FK（使用预测的global_orient）
                pred_joints_full = self.smplx_head.smplx_fk(
                    body_pose=smplx_params['body_pose'],
                    global_orient=smplx_params.get('global_orient', torch.zeros(batch_size, 3, device=device)),  # ⭐ 使用预测值！
                    betas=smplx_params['shape'],
                    left_hand_pose=smplx_params['left_hand_pose'],
                    right_hand_pose=smplx_params['right_hand_pose'],
                )  # (B, 127, 3)
                
                # Extract mo2cap2 joints (15 joints) - for baseline comparison
                pred_joints_3d_mo2cap2 = self.smplx_head.smplx_fk.extract_mo2cap2_joints(pred_joints_full)
                
                # ⭐ Extract new split joints
                pred_joints_3d_body = extract_body_joints(pred_joints_full)  # (B, 25, 3)
                pred_joints_3d_left_hand = extract_left_hand_local_joints(pred_joints_full)  # (B, 15, 3)
                pred_joints_3d_right_hand = extract_right_hand_local_joints(pred_joints_full)  # (B, 15, 3)
                
                # Extract wholebody joints (55 joints) - for compatibility
                pred_joints_3d_wholebody = self.smplx_head.smplx_fk.extract_wholebody_joints(pred_joints_full)
                
                # Extract GT 3D joints and SMPLX params from img_metas
                if img_metas is not None:
                    mo2cap2_joints_list = []
                    body_joints_list = []
                    left_hand_joints_list = []
                    right_hand_joints_list = []
                    wholebody_joints_list = []
                    gt_params = {}  # 存储GT SMPLX参数
                    
                    for meta in img_metas:
                        # GT mo2cap2 joints (15, 3) - baseline comparison
                        if 'mo2cap2_local_joints' in meta:
                            joints = meta['mo2cap2_local_joints']
                            if not isinstance(joints, torch.Tensor):
                                joints = torch.tensor(joints, dtype=torch.float32)
                            mo2cap2_joints_list.append(joints)
                        
                        # ⭐ GT body joints (25, 3)
                        if 'smplx_body_joints' in meta:
                            joints = meta['smplx_body_joints']
                            if not isinstance(joints, torch.Tensor):
                                joints = torch.tensor(joints, dtype=torch.float32)
                            body_joints_list.append(joints)
                        
                        # ⭐ GT left hand joints (15, 3) - local to wrist
                        if 'left_hand_local_joints' in meta:
                            joints = meta['left_hand_local_joints']
                            if not isinstance(joints, torch.Tensor):
                                joints = torch.tensor(joints, dtype=torch.float32)
                            left_hand_joints_list.append(joints)
                        
                        # ⭐ GT right hand joints (15, 3) - local to wrist
                        if 'right_hand_local_joints' in meta:
                            joints = meta['right_hand_local_joints']
                            if not isinstance(joints, torch.Tensor):
                                joints = torch.tensor(joints, dtype=torch.float32)
                            right_hand_joints_list.append(joints)
                        
                        # GT wholebody joints (55, 3) - for compatibility
                        if 'wholebody_local_joints' in meta:
                            joints = meta['wholebody_local_joints']
                            if not isinstance(joints, torch.Tensor):
                                joints = torch.tensor(joints, dtype=torch.float32)
                            wholebody_joints_list.append(joints)
                        
                        # Extract GT SMPLX parameters from metadata
                        for param_name in ['body_pose', 'global_orient', 'betas', 'left_hand_pose', 'right_hand_pose', 'transl']:
                            key = f'smplx_{param_name}'
                            if key in meta:
                                if param_name not in gt_params:
                                    gt_params[param_name] = []
                                param_value = meta[key]
                                if not isinstance(param_value, torch.Tensor):
                                    param_value = torch.tensor(param_value, dtype=torch.float32)
                                gt_params[param_name].append(param_value)
                    
                    # Stack GT joints
                    if len(mo2cap2_joints_list) > 0:
                        gt_joints_3d_mo2cap2 = torch.stack(mo2cap2_joints_list).to(device)
                    
                    if len(body_joints_list) > 0:
                        gt_joints_3d_body = torch.stack(body_joints_list).to(device)
                    
                    if len(left_hand_joints_list) > 0:
                        gt_joints_3d_left_hand = torch.stack(left_hand_joints_list).to(device)
                    
                    if len(right_hand_joints_list) > 0:
                        gt_joints_3d_right_hand = torch.stack(right_hand_joints_list).to(device)
                    
                    if len(wholebody_joints_list) > 0:
                        gt_joints_3d_wholebody = torch.stack(wholebody_joints_list).to(device)
                    
                    # Stack GT SMPLX parameters
                    if len(gt_params) > 0:
                        for param_name in gt_params:
                            if len(gt_params[param_name]) > 0:
                                gt_params[param_name] = torch.stack(gt_params[param_name]).to(device)
                        gt_smplx_params = gt_params
                        
            except Exception as e:
                print(f"⚠️  Warning: Failed to compute 3D joints for evaluation: {e}")
        
        # 8. Format output for evaluation
        results = {
            'smplx_params': smplx_params,
            'batch_size': batch_size,
        }
        
        # ⭐ Add mo2cap2 joints (15 joints) for evaluation
        if pred_joints_3d_mo2cap2 is not None:
            results['keypoints_3d_mo2cap2'] = pred_joints_3d_mo2cap2.detach().cpu().numpy()  # (B, 15, 3)
        if gt_joints_3d_mo2cap2 is not None:
            results['keypoints_3d_mo2cap2_gt'] = gt_joints_3d_mo2cap2.detach().cpu().numpy()  # (B, 15, 3)
        
        # ⭐ Add body joints (25 joints) - NEW
        if pred_joints_3d_body is not None:
            results['keypoints_3d_body'] = pred_joints_3d_body.detach().cpu().numpy()  # (B, 25, 3)
        if gt_joints_3d_body is not None:
            results['keypoints_3d_body_gt'] = gt_joints_3d_body.detach().cpu().numpy()  # (B, 25, 3)
        
        # ⭐ Add left hand joints (15 joints) - NEW
        if pred_joints_3d_left_hand is not None:
            results['keypoints_3d_left_hand'] = pred_joints_3d_left_hand.detach().cpu().numpy()  # (B, 15, 3)
        if gt_joints_3d_left_hand is not None:
            results['keypoints_3d_left_hand_gt'] = gt_joints_3d_left_hand.detach().cpu().numpy()  # (B, 15, 3)
        
        # ⭐ Add right hand joints (15 joints) - NEW
        if pred_joints_3d_right_hand is not None:
            results['keypoints_3d_right_hand'] = pred_joints_3d_right_hand.detach().cpu().numpy()  # (B, 15, 3)
        if gt_joints_3d_right_hand is not None:
            results['keypoints_3d_right_hand_gt'] = gt_joints_3d_right_hand.detach().cpu().numpy()  # (B, 15, 3)
        
        # ⭐ Add wholebody joints (55 joints) for compatibility  
        if pred_joints_3d_wholebody is not None:
            results['keypoints_3d_wholebody'] = pred_joints_3d_wholebody.detach().cpu().numpy()  # (B, 55, 3)
        else:
            print(f"❌ ERROR: pred_wholebody is None in forward_test! SMPLX FK may have failed.")
            
        if gt_joints_3d_wholebody is not None:
            results['keypoints_3d_wholebody_gt'] = gt_joints_3d_wholebody.detach().cpu().numpy()  # (B, 55, 3)
        else:
            # 这个警告是必要的，因为dataset声称有wholebody但pipeline没传过来
            print(f"⚠️  WARNING: gt_wholebody is None! Check if 'wholebody_local_joints' is in meta_keys of CollectDual")
        
        # Add GT SMPLX parameters for evaluation
        if gt_smplx_params is not None:
            results['smplx_params_gt'] = gt_smplx_params
        
        # Add image paths if available
        if img_metas is not None:
            results['pov_image_paths'] = [
                meta.get('pov_image_file', '') for meta in img_metas
            ]
            results['third_image_paths'] = [
                meta.get('third_image_file', '') for meta in img_metas
            ]
        
        return results
    
    def forward_dummy(self, pov_img, third_img):
        """
        Forward pass for model analysis (e.g., FLOPs counting).
        
        Args:
            pov_img (Tensor): POV images (B, 3, H, W)
            third_img (Tensor): 3rd images (B, 3, H, W)
        
        Returns:
            dict: Output SMPLX parameters
        """
        # Same as forward_test but without metadata processing
        pov_features = self.pov_backbone(pov_img)
        if isinstance(pov_features, tuple):
            pov_features = pov_features[0]
        if len(pov_features.shape) == 4:
            B, D, H, W = pov_features.shape
            pov_features = pov_features.flatten(2).transpose(1, 2)
        
        third_features, task_tokens = self.third_backbone(third_img)
        
        # Split task tokens
        shape_token = task_tokens[:, 0, :]
        body_pose_tokens = task_tokens[:, 1:, :]
        
        fused_task_tokens = self.fusion_neck(pov_features, third_features, task_tokens)
        
        # Split fused tokens
        fused_shape_token = fused_task_tokens[:, 0, :]
        fused_body_pose_tokens = fused_task_tokens[:, 1:, :]
        
        smplx_params = self.smplx_head(fused_body_pose_tokens, fused_shape_token)
        
        return smplx_params
    
    def show_result(self, **kwargs):
        """Visualize prediction results (can be implemented later)."""
        raise NotImplementedError
    
    @staticmethod
    def _parse_losses(losses):
        """
        Parse the raw outputs (losses) of the network.
        
        Args:
            losses (dict): Raw output of the network
        
        Returns:
            tuple[Tensor, dict]: (loss, log_vars)
        """
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')
        
        loss = sum(_value for _key, _value in log_vars.items()
                  if 'loss' in _key)
        
        log_vars['loss'] = loss
        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                loss_value = loss_value.data.clone()
                torch.distributed.all_reduce(loss_value.div_(torch.distributed.get_world_size()))
            log_vars[loss_name] = loss_value.item()
        
        return loss, log_vars
    
    def train_step(self, data_batch, optimizer, **kwargs):
        """
        Training step function.
        
        Args:
            data_batch (dict): Batch data from dataloader
            optimizer: Optimizer instance
        
        Returns:
            dict: Training outputs including loss and log variables
        """
        # Extract data from batch
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        
        # Reconstruct smplx_params dict from flattened keys
        # CollectDual flattens: smplx_body_pose, smplx_global_orient, etc.
        target = {}
        for key in list(data_batch.keys()):
            if key.startswith('smplx_'):
                param_name = key.replace('smplx_', '')
                target[param_name] = data_batch[key]
        
        target_weight = data_batch.get('smplx_params_weight', None)
        img_metas = data_batch.get('img_metas', None)
        
        # Forward pass
        losses = self.forward(
            pov_img, third_img,
            target=target,
            target_weight=target_weight,
            img_metas=img_metas,
            return_loss=True
        )
        
        # Parse losses
        loss, log_vars = self._parse_losses(losses)
        
        outputs = dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=len(img_metas) if img_metas else pov_img.size(0)
        )
        
        return outputs
    
    def val_step(self, data_batch, optimizer=None, **kwargs):
        """
        Validation step function.
        
        Validation时需要同时：
        1. 计算losses（包括3D joint losses）→ 用于TensorBoard监控
        2. 返回predictions（包括3D joints）→ 用于evaluation metrics（MPJPE, PA-MPJPE等）
        
        Args:
            data_batch (dict): Batch data from dataloader
            optimizer: Not used, for API consistency
        
        Returns:
            dict: Validation outputs包含losses和predictions
        """
        # Extract data from batch
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        img_metas = data_batch.get('img_metas', None)
        
        # Reconstruct smplx_params dict from flattened keys
        target = {}
        for key in list(data_batch.keys()):
            if key.startswith('smplx_'):
                param_name = key.replace('smplx_', '')
                target[param_name] = data_batch[key]
        
        target_weight = data_batch.get('smplx_params_weight', None)
        
        # ⭐⭐⭐ 关键：validation时同时计算losses和predictions ⭐⭐⭐
        
        # 1. 计算losses（用于TensorBoard监控）
        losses = self.forward(
            pov_img, third_img,
            target=target,
            target_weight=target_weight,
            img_metas=img_metas,
            return_loss=True
        )
        
        # 2. 获取predictions（用于evaluation metrics）
        with torch.no_grad():
            results = self.forward(
                pov_img, third_img,
                img_metas=img_metas,
                return_loss=False
            )
        
        # 3. 将losses解析并添加到results中
        # 这样既有losses用于监控，也有predictions用于metrics计算
        loss, log_vars = self._parse_losses(losses)
        
        # ⭐ 关键：直接将results作为输出，但添加loss信息
        # evaluation代码期望直接看到 keypoints_3d_mo2cap2, keypoints_3d_wholebody等
        results['loss'] = loss
        results['log_vars'] = log_vars
        results['num_samples'] = len(img_metas) if img_metas else pov_img.size(0)
        
        return results
