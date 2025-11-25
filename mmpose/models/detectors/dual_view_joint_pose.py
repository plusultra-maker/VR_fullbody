# Copyright (c) OpenMMLab. All rights reserved.
"""
Dual-View Joint Pose Estimator for Direct Joint Position Prediction

This detector predicts 3D joint positions directly instead of SMPLX parameters.
No SMPLX FK is needed - joints are predicted end-to-end.

Architecture Pipeline:
1. POV Stream: POV image → UndistortViT → ego tokens
2. 3rd Stream: 3rd image → ViTWithTaskTokens → 3rd tokens + task tokens  
3. Fusion: [ego, 3rd, task tokens] → CrossViewFusion → fused task tokens
4. Regression: fused task tokens → BodyJointNet → 3D joint positions directly

Differences from DualViewPose:
- Head outputs joint positions (not SMPLX params)
- No SMPLX FK needed
- Losses are pure MPJPE on joints
- Simpler, more direct optimization
"""

import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict

from mmpose.core.evaluation import pose_pck_accuracy
from ..builder import POSENETS, build_backbone, build_neck, build_head
from .base import BasePose


@POSENETS.register_module()
class DualViewJointPose(BasePose):
    """
    Dual-View Joint Pose Estimator for Direct Joint Position Prediction
    
    ⭐⭐⭐ 新架构：直接预测关节位置，不经过SMPLX参数化 ⭐⭐⭐
    
    Integrates egocentric (POV) and third-person views to directly predict
    3D joint positions. Bypasses SMPLX parameterization for more direct
    optimization.
    
    Args:
        pov_backbone (dict): Config for POV backbone (UndistortViT)
        third_backbone (dict): Config for 3rd view backbone (VisionTransformerWithTaskTokens)
        fusion_neck (dict): Config for cross-view fusion module (CrossViewFusion)
        joint_head (dict): Config for joint prediction head (BodyJointNet)
        train_cfg (dict, optional): Training configuration
        test_cfg (dict, optional): Testing configuration
        pretrained (str, optional): Path to pretrained weights
        init_cfg (dict, optional): Initialization configuration
    """
    
    def __init__(self,
                 pov_backbone,
                 third_backbone,
                 fusion_neck,
                 joint_head,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 task_tokens_cfg=None,
                 init_cfg=None):
        super().__init__()
        
        # Build dual-stream backbones
        self.pov_backbone = build_backbone(pov_backbone)
        self.third_backbone = build_backbone(third_backbone)
        
        # Build fusion module
        self.fusion_neck = build_neck(fusion_neck)
        
        # Build joint prediction head
        self.joint_head = build_head(joint_head)
        
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        
        self.init_weights(pretrained=pretrained)
    
    def init_weights(self, pretrained=None):
        """Initialize model weights."""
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
        if hasattr(self.joint_head, 'init_weights'):
            self.joint_head.init_weights()
    
    def forward(self,
                pov_img,
                third_img,
                target=None,
                target_weight=None,
                img_metas=None,
                return_loss=True,
                **kwargs):
        """
        Forward pass.
        
        Args:
            pov_img (Tensor): POV fisheye images (B, 3, H, W)
            third_img (Tensor): 3rd person images (B, 3, H, W)
            target (dict, optional): Ground truth (shape params)
            target_weight (dict, optional): Deprecated
            img_metas (list[dict], optional): Image metadata
            return_loss (bool): Whether to return losses or predictions
        
        Returns:
            dict: Losses (if return_loss=True) or predictions (if False)
        """
        if return_loss:
            return self.forward_train(pov_img, third_img, target, target_weight, img_metas)
        else:
            return self.forward_test(pov_img, third_img, img_metas)
    
    def forward_train(self, pov_img, third_img, target=None, target_weight=None, img_metas=None):
        """
        Forward pass for training.
        
        ⭐⭐⭐ 直接预测关节位置，无SMPLX FK ⭐⭐⭐
        
        Args:
            pov_img (Tensor): POV fisheye images (B, 3, H, W)
            third_img (Tensor): 3rd person images (B, 3, H, W)
            target (dict): Ground truth (shape params)
            target_weight (dict, optional): Deprecated
            img_metas (list[dict]): Image metadata containing GT joints
        
        Returns:
            dict: Losses
        """
        # 1. POV stream: Extract ego tokens
        pov_features = self.pov_backbone(pov_img)
        if isinstance(pov_features, tuple):
            pov_features = pov_features[0]
        if len(pov_features.shape) == 4:
            B, D, H, W = pov_features.shape
            pov_features = pov_features.flatten(2).transpose(1, 2)
        
        # 2. 3rd stream: Extract 3rd tokens + task tokens
        third_features, task_tokens = self.third_backbone(third_img)
        
        # 3. Cross-view fusion
        fused_task_tokens = self.fusion_neck(pov_features, third_features, task_tokens)
        
        # 4. Extract GT 3D joints from img_metas
        target_joints_3d_body = None
        target_joints_3d_left_hand = None
        target_joints_3d_right_hand = None
        
        if img_metas is not None:
            # Handle DataContainer wrapping
            if hasattr(img_metas, 'data'):
                img_metas = img_metas.data
            
            if isinstance(img_metas, list) and len(img_metas) > 0:
                # Extract body joints (25 joints)
                if 'smplx_body_joints' in img_metas[0]:
                    body_list = [meta['smplx_body_joints'] for meta in img_metas]
                    target_joints_3d_body = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in body_list
                    ]).to(pov_img.device)  # (B, 25, 3)
                
                # Extract left hand joints (15 joints, wrist-local)
                if 'left_hand_local_joints' in img_metas[0]:
                    left_hand_list = [meta['left_hand_local_joints'] for meta in img_metas]
                    target_joints_3d_left_hand = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in left_hand_list
                    ]).to(pov_img.device)  # (B, 15, 3)
                
                # Extract right hand joints (15 joints, wrist-local)
                if 'right_hand_local_joints' in img_metas[0]:
                    right_hand_list = [meta['right_hand_local_joints'] for meta in img_metas]
                    target_joints_3d_right_hand = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in right_hand_list
                    ]).to(pov_img.device)  # (B, 15, 3)
        
        # 5. Compute losses (direct MPJPE, no SMPLX FK)
        losses = self.joint_head.get_loss(
            self.joint_head(fused_task_tokens),
            target,
            target_weight,
            target_joints_3d_body=target_joints_3d_body,
            target_joints_3d_left_hand=target_joints_3d_left_hand,
            target_joints_3d_right_hand=target_joints_3d_right_hand
        )
        
        return losses
    
    def forward_test(self, pov_img, third_img, img_metas=None, **kwargs):
        """
        Forward pass for testing/inference.
        
        Args:
            pov_img (Tensor): POV fisheye images (B, 3, H, W)
            third_img (Tensor): 3rd person images (B, 3, H, W)
            img_metas (list[dict], optional): Image metadata
        
        Returns:
            dict: Predictions including joint positions
        """
        # 1. POV stream
        pov_features = self.pov_backbone(pov_img)
        if isinstance(pov_features, tuple):
            pov_features = pov_features[0]
        if len(pov_features.shape) == 4:
            B, D, H, W = pov_features.shape
            pov_features = pov_features.flatten(2).transpose(1, 2)
        
        # 2. 3rd stream
        third_features, task_tokens = self.third_backbone(third_img)
        
        # 3. Fusion
        fused_task_tokens = self.fusion_neck(pov_features, third_features, task_tokens)
        
        # 4. Predict joint positions
        output = self.joint_head(fused_task_tokens)
        
        # 5. Format results for evaluation
        # ⭐ 使用dataset期望的key名称
        results = {
            'shape': output['shape'].cpu().numpy(),  # (B, 10)
            'keypoints_3d_body': output['body_joints_3d'].cpu().numpy(),  # (B, 25, 3)
            'keypoints_3d_left_hand': output['left_hand_joints_3d'].cpu().numpy(),  # (B, 15, 3)
            'keypoints_3d_right_hand': output['right_hand_joints_3d'].cpu().numpy(),  # (B, 15, 3)
        }
        
        # Extract GT joints if available (for evaluation)
        if img_metas is not None:
            if hasattr(img_metas, 'data'):
                img_metas = img_metas.data
            
            if isinstance(img_metas, list) and len(img_metas) > 0:
                # GT body joints
                if 'smplx_body_joints' in img_metas[0]:
                    body_list = [meta['smplx_body_joints'] for meta in img_metas]
                    gt_body = np.stack([
                        j if isinstance(j, np.ndarray) else j.cpu().numpy()
                        for j in body_list
                    ])
                    results['keypoints_3d_body_gt'] = gt_body  # (B, 25, 3)
                
                # GT left hand joints
                if 'left_hand_local_joints' in img_metas[0]:
                    left_hand_list = [meta['left_hand_local_joints'] for meta in img_metas]
                    gt_left = np.stack([
                        j if isinstance(j, np.ndarray) else j.cpu().numpy()
                        for j in left_hand_list
                    ])
                    results['keypoints_3d_left_hand_gt'] = gt_left  # (B, 15, 3)
                
                # GT right hand joints
                if 'right_hand_local_joints' in img_metas[0]:
                    right_hand_list = [meta['right_hand_local_joints'] for meta in img_metas]
                    gt_right = np.stack([
                        j if isinstance(j, np.ndarray) else j.cpu().numpy()
                        for j in right_hand_list
                    ])
                    results['keypoints_3d_right_hand_gt'] = gt_right  # (B, 15, 3)
                
                # Add image paths
                results['pov_image_paths'] = [
                    meta.get('pov_image_file', '') for meta in img_metas
                ]
                results['third_image_paths'] = [
                    meta.get('third_image_file', '') for meta in img_metas
                ]
        
        return results
    
    def forward_dummy(self, pov_img, third_img):
        """Forward pass for model analysis (e.g., FLOPs counting)."""
        pov_features = self.pov_backbone(pov_img)
        if isinstance(pov_features, tuple):
            pov_features = pov_features[0]
        if len(pov_features.shape) == 4:
            B, D, H, W = pov_features.shape
            pov_features = pov_features.flatten(2).transpose(1, 2)
        
        third_features, task_tokens = self.third_backbone(third_img)
        fused_task_tokens = self.fusion_neck(pov_features, third_features, task_tokens)
        output = self.joint_head(fused_task_tokens)
        
        return output
    
    def show_result(self, **kwargs):
        """Visualize prediction results (can be implemented later)."""
        raise NotImplementedError
    
    @staticmethod
    def _parse_losses(losses):
        """Parse the raw outputs (losses) of the network."""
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
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                loss_value = loss_value.data.clone()
                torch.distributed.all_reduce(loss_value.div_(torch.distributed.get_world_size()))
            log_vars[loss_name] = loss_value.item()
        
        return loss, log_vars
    
    def train_step(self, data_batch, optimizer, **kwargs):
        """Training step function."""
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        
        # Reconstruct target dict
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
        """Validation step function."""
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        img_metas = data_batch.get('img_metas', None)
        
        # Reconstruct target dict
        target = {}
        for key in list(data_batch.keys()):
            if key.startswith('smplx_'):
                param_name = key.replace('smplx_', '')
                target[param_name] = data_batch[key]
        
        target_weight = data_batch.get('smplx_params_weight', None)
        
        # 1. Compute losses
        losses = self.forward(
            pov_img, third_img,
            target=target,
            target_weight=target_weight,
            img_metas=img_metas,
            return_loss=True
        )
        
        # 2. Get predictions
        with torch.no_grad():
            results = self.forward(
                pov_img, third_img,
                img_metas=img_metas,
                return_loss=False
            )
        
        # 3. Parse losses and add to results
        loss, log_vars = self._parse_losses(losses)
        results['loss'] = loss
        results['log_vars'] = log_vars
        results['num_samples'] = len(img_metas) if img_metas else pov_img.size(0)
        
        return results
