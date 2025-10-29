# Copyright (c) OpenMMLab. All rights reserved.
"""
SMPLX Regression Head for Dual-View Pose Estimation

This head regresses SMPLX body model parameters directly from fused task tokens.
Unlike traditional 3D pose estimation that predicts joint coordinates, this approach
predicts the parametric representation (pose, shape, translation) which can then be
used to generate a full body mesh.

SMPLX Parameters:
- body_pose: 63 dims (21 body joints × 3 rotation params)
- betas: 10 dims (body shape PCA coefficients)
- global_orient: 3 dims (root orientation)
- transl: 3 dims (root translation)
- left_hand_pose: 45 dims (15 hand joints × 3)
- right_hand_pose: 45 dims (15 hand joints × 3)
Total: 169 dims
"""

import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule

from ..builder import HEADS


@HEADS.register_module()
class SMPLXRegressionHead(BaseModule):
    """
    SMPLX Parameter Regression Head
    
    Regresses SMPLX body model parameters from fused task tokens using a
    simple MLP architecture. The head pools task tokens and applies multiple
    fully-connected layers to predict all SMPLX parameters jointly.
    
    Args:
        input_dim (int): Input feature dimension. Default: 768
        hidden_dim (int): Hidden layer dimension. Default: 1024
        output_dim (int): Total output dimension (sum of all SMPLX params). Default: 169
        num_layers (int): Number of MLP layers. Default: 2
        dropout (float): Dropout rate. Default: 0.1
        pooling_type (str): Token pooling method ('mean', 'max', 'first'). Default: 'mean'
        param_split (dict): Dictionary specifying how to split output into SMPLX params.
                           Default splits for 169-dim output.
        loss_cfg (dict): Loss configuration. Default: MSE loss with parameter-specific weights
        init_cfg (dict or list[dict], optional): Initialization config dict.
    
    Architecture:
        Input: fused_task_tokens (B, N_task, D)
          ↓
        Token Pooling (mean/max/first) → (B, D)
          ↓
        MLP Layer 1: Linear(D, hidden_dim) + LayerNorm + ReLU + Dropout
          ↓
        MLP Layer 2: Linear(hidden_dim, hidden_dim) + LayerNorm + ReLU + Dropout
          ↓
        Output Layer: Linear(hidden_dim, output_dim)
          ↓
        Split into SMPLX parameter dict
          ↓
        Output: {body_pose, betas, global_orient, transl, left_hand_pose, right_hand_pose}
    
    Example:
        >>> head = SMPLXRegressionHead(input_dim=768, hidden_dim=1024, output_dim=169)
        >>> fused_tokens = torch.randn(8, 6, 768)  # (B, N_task, D)
        >>> smplx_params = head(fused_tokens)
        >>> print(smplx_params.keys())  # dict_keys(['body_pose', 'betas', ...])
        >>> print(smplx_params['body_pose'].shape)  # torch.Size([8, 63])
    """
    
    def __init__(self,
                 input_dim=768,
                 hidden_dim=1024,
                 output_dim=169,
                 num_layers=2,
                 dropout=0.1,
                 pooling_type='mean',
                 param_split=None,
                 loss_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.pooling_type = pooling_type
        
        # Default SMPLX parameter split (169 dims total)
        if param_split is None:
            self.param_split = {
                'body_pose': 63,        # 21 joints × 3
                'betas': 10,            # shape parameters
                'global_orient': 3,     # root orientation
                'transl': 3,            # root translation
                'left_hand_pose': 45,   # 15 joints × 3
                'right_hand_pose': 45,  # 15 joints × 3
            }
        else:
            self.param_split = param_split
        
        # Verify output dimension matches split
        total_split = sum(self.param_split.values())
        assert total_split == output_dim, (
            f"Parameter split sum ({total_split}) must equal output_dim ({output_dim})"
        )
        
        # Default loss configuration
        if loss_cfg is None:
            self.loss_cfg = {
                'type': 'mse',
                'weights': {
                    'body_pose': 1.0,
                    'betas': 0.1,           # Lower weight for shape
                    'global_orient': 1.0,
                    'transl': 1.0,
                    'left_hand_pose': 0.5,  # Lower weight for hands
                    'right_hand_pose': 0.5,
                }
            }
        else:
            self.loss_cfg = loss_cfg
        
        # Build MLP regression head
        layers = []
        in_dim = input_dim
        
        # Hidden layers
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        # Output layer (no activation)
        layers.append(nn.Linear(in_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # Token pooling layer
        if pooling_type == 'mean':
            self.pool = lambda x: x.mean(dim=1)
        elif pooling_type == 'max':
            self.pool = lambda x: x.max(dim=1)[0]
        elif pooling_type == 'first':
            self.pool = lambda x: x[:, 0, :]
        else:
            raise ValueError(f"Unsupported pooling type: {pooling_type}")
    
    def init_weights(self):
        """Initialize weights with Xavier uniform for linear layers."""
        super().init_weights()
        
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
    
    def forward(self, fused_task_tokens):
        """
        Forward pass to regress SMPLX parameters.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_task, D)
        
        Returns:
            dict: Dictionary of SMPLX parameters
                - body_pose: (B, 63)
                - betas: (B, 10)
                - global_orient: (B, 3)
                - transl: (B, 3)
                - left_hand_pose: (B, 45)
                - right_hand_pose: (B, 45)
        """
        B = fused_task_tokens.shape[0]
        
        # 1. Pool task tokens: (B, N_task, D) → (B, D)
        pooled = self.pool(fused_task_tokens)
        
        # 2. MLP regression: (B, D) → (B, output_dim)
        params_flat = self.mlp(pooled)
        
        # 3. Split into individual SMPLX parameters
        smplx_params = self._split_params(params_flat)
        
        return smplx_params
    
    def _split_params(self, params_flat):
        """
        Split flattened parameters into SMPLX parameter dictionary.
        
        Args:
            params_flat (Tensor): Flattened parameters (B, output_dim)
        
        Returns:
            dict: Dictionary of SMPLX parameters
        """
        smplx_params = {}
        start_idx = 0
        
        for param_name, param_dim in self.param_split.items():
            end_idx = start_idx + param_dim
            smplx_params[param_name] = params_flat[:, start_idx:end_idx]
            start_idx = end_idx
        
        return smplx_params
    
    def get_loss(self, output, target, target_weight=None):
        """
        Calculate loss for SMPLX parameters.
        
        Args:
            output (dict): Predicted SMPLX parameters from forward()
            target (dict): Ground truth SMPLX parameters with same keys
            target_weight (dict, optional): Per-parameter loss weights
        
        Returns:
            dict: Dictionary of losses
                - {param_name}_loss: Loss for each parameter
                - total_loss: Weighted sum of all losses
        """
        losses = {}
        total_loss = 0.0
        
        # Use configured weights if target_weight not provided
        if target_weight is None:
            target_weight = self.loss_cfg.get('weights', {})
        
        # Calculate loss for each SMPLX parameter
        for param_name in self.param_split.keys():
            if param_name not in output or param_name not in target:
                continue
            
            pred = output[param_name]
            gt = target[param_name]
            
            # MSE loss
            if self.loss_cfg['type'] == 'mse':
                loss = nn.functional.mse_loss(pred, gt, reduction='mean')
            elif self.loss_cfg['type'] == 'l1':
                loss = nn.functional.l1_loss(pred, gt, reduction='mean')
            else:
                raise ValueError(f"Unsupported loss type: {self.loss_cfg['type']}")
            
            # Apply parameter-specific weight
            weight = target_weight.get(param_name, 1.0)
            weighted_loss = weight * loss
            
            # Store individual losses
            losses[f'{param_name}_loss'] = loss
            total_loss += weighted_loss
        
        losses['total_loss'] = total_loss
        
        return losses
    
    def get_accuracy(self, output, target, target_weight=None):
        """
        Calculate accuracy metrics for SMPLX parameters.
        Currently computes per-parameter mean absolute error.
        
        Args:
            output (dict): Predicted SMPLX parameters
            target (dict): Ground truth SMPLX parameters
            target_weight (dict, optional): Not used, for API consistency
        
        Returns:
            dict: Dictionary of accuracy metrics
                - {param_name}_mae: Mean absolute error for each parameter
                - avg_mae: Average MAE across all parameters
        """
        accuracies = {}
        total_mae = 0.0
        num_params = 0
        
        for param_name in self.param_split.keys():
            if param_name not in output or param_name not in target:
                continue
            
            pred = output[param_name]
            gt = target[param_name]
            
            # Mean absolute error
            mae = torch.mean(torch.abs(pred - gt)).item()
            accuracies[f'{param_name}_mae'] = mae
            
            total_mae += mae
            num_params += 1
        
        if num_params > 0:
            accuracies['avg_mae'] = total_mae / num_params
        
        return accuracies
    
    def forward_train(self, fused_task_tokens, target, target_weight=None):
        """
        Forward pass for training with loss calculation.
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_task, D)
            target (dict): Ground truth SMPLX parameters
            target_weight (dict, optional): Per-parameter loss weights
        
        Returns:
            tuple: (output, losses)
                - output: Predicted SMPLX parameters dict
                - losses: Loss dictionary
        """
        output = self.forward(fused_task_tokens)
        losses = self.get_loss(output, target, target_weight)
        return output, losses
    
    def forward_test(self, fused_task_tokens):
        """
        Forward pass for testing (inference only).
        
        Args:
            fused_task_tokens (Tensor): Fused task tokens (B, N_task, D)
        
        Returns:
            dict: Predicted SMPLX parameters
        """
        return self.forward(fused_task_tokens)
    
    def extra_repr(self):
        """Extra information for model printing."""
        return (
            f'input_dim={self.input_dim}, '
            f'hidden_dim={self.hidden_dim}, '
            f'output_dim={self.output_dim}, '
            f'pooling={self.pooling_type}, '
            f'params={list(self.param_split.keys())}'
        )
