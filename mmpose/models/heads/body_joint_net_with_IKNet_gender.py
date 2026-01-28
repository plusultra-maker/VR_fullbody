# Copyright (c) OpenMMLab. All rights reserved.
"""
Body Joint Net with IKNet and Gender Support

Extended from BodyJointNetWithIKNet:
1. Enhanced Gender Support in IKNet
2. Visibility-based Masking for Hand Losses
"""
import torch
import torch.nn as nn
from ..builder import HEADS
from .body_joint_net_with_IKNet import BodyJointNetWithIKNet


@HEADS.register_module()
class BodyJointNetWithIKNetGender(BodyJointNetWithIKNet):
    """
    Body Joint Net with IKNet and Gender Support
    
    Extends BodyJointNetWithIKNet with:
    1. Gender passed through forward() to IKNet
    2. Visibility-based masking for hand losses
    
    Args:
        Same as BodyJointNetWithIKNet
    """
    
    def __init__(self, **kwargs):
        # Ensure use_gender_in_iknet is enabled by default
        if 'use_gender_in_iknet' not in kwargs:
            kwargs['use_gender_in_iknet'] = True
        super().__init__(**kwargs)
        
    def forward(self, fused_task_tokens, gender=None):
        """
        Forward pass with gender support for IKNet.
        
        Simply calls parent's forward() with gender parameter.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens from backbone/neck
            gender (Tensor, optional): Gender one-hot encoding (B, 2)
        
        Returns:
            dict: Predicted outputs from parent class
        """
        # Parent class (BodyJointNetWithIKNet) already handles gender parameter
        return super().forward(fused_task_tokens, gender=gender)
    
    def get_loss(self, output, target, target_weight=None,
                 target_joints_3d_body=None,
                 target_joints_3d_left_hand=None,
                 target_joints_3d_right_hand=None,
                 gender=None,
                 left_hand_mask=None,
                 right_hand_mask=None):
        """
        Calculate loss with visibility masking for hand joints.
        
        Args:
            output (dict): Predicted outputs from forward()
            target (dict): Ground truth targets
            target_weight (dict, optional): Deprecated
            target_joints_3d_body (Tensor, optional): GT body joints (B, J, 3)
            target_joints_3d_left_hand (Tensor, optional): GT left hand joints (B, J, 3)
            target_joints_3d_right_hand (Tensor, optional): GT right hand joints (B, J, 3)
            gender (Tensor, optional): Gender one-hot (B, 2) - not used in loss, only for IKNet
            left_hand_mask (Tensor, optional): Visibility mask (B,) for left hand
                1.0 = visible (use in loss), 0.0 = not visible (skip in loss)
            right_hand_mask (Tensor, optional): Visibility mask (B,) for right hand
        
        Returns:
            dict: Dictionary of losses with visibility masking applied
        """
        losses = {}
        
        # ============ Shape Parameter Loss ============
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
            
            min_joints = min(pred_body.shape[1], gt_body.shape[1])
            pred_body = pred_body[:, :min_joints, :]
            gt_body = gt_body[:, :min_joints, :]
            
            # Per-sample MPJPE
            mpjpe_per_sample = torch.norm(pred_body - gt_body, dim=-1).mean(dim=-1)  # (B,)
            mpjpe_body = mpjpe_per_sample.mean()
            losses['mpjpe_loss_body'] = mpjpe_body * self.loss_weight_joint_body
        
        # ============ Left Hand Joint Loss with Visibility Masking ============
        if 'left_hand_joints_3d' in output and target_joints_3d_left_hand is not None:
            pred_lhand = output['left_hand_joints_3d']
            gt_lhand = target_joints_3d_left_hand
            
            min_joints = min(pred_lhand.shape[1], gt_lhand.shape[1])
            pred_lhand = pred_lhand[:, :min_joints, :]
            gt_lhand = gt_lhand[:, :min_joints, :]
            
            # Per-sample MPJPE
            mpjpe_per_sample = torch.norm(pred_lhand - gt_lhand, dim=-1).mean(dim=-1)  # (B,)
            
            # Apply visibility mask
            if left_hand_mask is not None and left_hand_mask.sum() > 0:
                masked_mpjpe = (mpjpe_per_sample * left_hand_mask).sum() / left_hand_mask.sum()
            else:
                masked_mpjpe = mpjpe_per_sample.mean()
                
            losses['mpjpe_loss_left_hand'] = masked_mpjpe * self.loss_weight_joint_left_hand
        
        # ============ Right Hand Joint Loss with Visibility Masking ============
        if 'right_hand_joints_3d' in output and target_joints_3d_right_hand is not None:
            pred_rhand = output['right_hand_joints_3d']
            gt_rhand = target_joints_3d_right_hand
            
            min_joints = min(pred_rhand.shape[1], gt_rhand.shape[1])
            pred_rhand = pred_rhand[:, :min_joints, :]
            gt_rhand = gt_rhand[:, :min_joints, :]
            
            # Per-sample MPJPE
            mpjpe_per_sample = torch.norm(pred_rhand - gt_rhand, dim=-1).mean(dim=-1)  # (B,)
            
            # Apply visibility mask
            if right_hand_mask is not None and right_hand_mask.sum() > 0:
                masked_mpjpe = (mpjpe_per_sample * right_hand_mask).sum() / right_hand_mask.sum()
            else:
                masked_mpjpe = mpjpe_per_sample.mean()
                
            losses['mpjpe_loss_right_hand'] = masked_mpjpe * self.loss_weight_joint_right_hand
            
        # ============ IKNet Rotation Losses with Visibility Masking ============
        if 'pred_body_rot' in output:
            # 1. Body Rotations
            gt_body_rot = None
            
            if 'global_orient_6d' in target and 'body_pose_6d' in target:
                gt_global_orient_6d = target['global_orient_6d']
                gt_body_pose_6d = target['body_pose_6d']
                gt_body_rot = torch.cat([gt_global_orient_6d, gt_body_pose_6d], dim=1)
            
            if gt_body_rot is not None:
                loss_ik_body = nn.functional.mse_loss(output['pred_body_rot'], gt_body_rot)
                losses['loss_ik_body'] = loss_ik_body * self.loss_weight_ik_body
            
            # 2. Left Hand Rotations with Visibility Masking
            gt_lhand_pose = None
            if 'smplx_params' in target and 'left_hand_pose' in target['smplx_params']:
                gt_lhand_pose = target['smplx_params']['left_hand_pose']
            elif 'left_hand_pose' in target:
                gt_lhand_pose = target['left_hand_pose']
            
            if gt_lhand_pose is not None and 'pred_lhand_rot' in output:
                # Per-sample loss
                loss_per_sample = ((output['pred_lhand_rot'] - gt_lhand_pose) ** 2).mean(dim=-1)  # (B,)
                
                if left_hand_mask is not None and left_hand_mask.sum() > 0:
                    loss_ik_lhand = (loss_per_sample * left_hand_mask).sum() / left_hand_mask.sum()
                else:
                    loss_ik_lhand = loss_per_sample.mean()
                    
                losses['loss_ik_lhand'] = loss_ik_lhand * self.loss_weight_ik_hand
                
            # 3. Right Hand Rotations with Visibility Masking
            gt_rhand_pose = None
            if 'smplx_params' in target and 'right_hand_pose' in target['smplx_params']:
                gt_rhand_pose = target['smplx_params']['right_hand_pose']
            elif 'right_hand_pose' in target:
                gt_rhand_pose = target['right_hand_pose']
            
            if gt_rhand_pose is not None and 'pred_rhand_rot' in output:
                # Per-sample loss
                loss_per_sample = ((output['pred_rhand_rot'] - gt_rhand_pose) ** 2).mean(dim=-1)  # (B,)
                
                if right_hand_mask is not None and right_hand_mask.sum() > 0:
                    loss_ik_rhand = (loss_per_sample * right_hand_mask).sum() / right_hand_mask.sum()
                else:
                    loss_ik_rhand = loss_per_sample.mean()
                    
                losses['loss_ik_rhand'] = loss_ik_rhand * self.loss_weight_ik_hand
        
        return losses
    
    def forward_train(self, fused_task_tokens, target, target_weight=None,
                     target_joints_3d_body=None,
                     target_joints_3d_left_hand=None,
                     target_joints_3d_right_hand=None,
                     gender=None,
                     left_hand_mask=None,
                     right_hand_mask=None):
        """
        Forward pass for training with loss calculation.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_total, feat_dim)
            target (dict): Ground truth
            target_weight (dict, optional): Deprecated
            target_joints_3d_body (Tensor, optional): GT body joints
            target_joints_3d_left_hand (Tensor, optional): GT left hand joints
            target_joints_3d_right_hand (Tensor, optional): GT right hand joints
            gender (Tensor, optional): Gender one-hot (B, 2)
            left_hand_mask (Tensor, optional): Visibility mask for left hand
            right_hand_mask (Tensor, optional): Visibility mask for right hand
        
        Returns:
            tuple: (output, losses)
        """
        output = self.forward(fused_task_tokens, gender=gender)
        losses = self.get_loss(
            output, target, target_weight,
            target_joints_3d_body=target_joints_3d_body,
            target_joints_3d_left_hand=target_joints_3d_left_hand,
            target_joints_3d_right_hand=target_joints_3d_right_hand,
            gender=gender,
            left_hand_mask=left_hand_mask,
            right_hand_mask=right_hand_mask
        )
        return output, losses
    
    def forward_test(self, fused_task_tokens, gender=None):
        """
        Forward pass for inference.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens
            gender (Tensor, optional): Gender one-hot (B, 2)
        
        Returns:
            dict: Predicted outputs
        """
        return self.forward(fused_task_tokens, gender=gender)
