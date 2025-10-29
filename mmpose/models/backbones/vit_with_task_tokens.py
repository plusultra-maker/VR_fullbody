# Copyright (c) OpenMMLab. All rights reserved.
"""
Vision Transformer with Task Tokens for 3rd Person View

This module extends the standard Vision Transformer by adding learnable task tokens
that serve as query vectors to extract pose information from image tokens through
self-attention mechanism.

Key differences from standard ViT:
- Adds learnable task tokens (nn.Parameter)
- Concatenates task tokens with image tokens before Transformer blocks
- Returns separated (image_tokens, task_tokens) for downstream fusion

Design inspired by SMPLer-X and token-based pose estimation methods.
"""

import logging
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from .vit import ViT
from ..builder import BACKBONES


@BACKBONES.register_module()
class VisionTransformerWithTaskTokens(ViT):
    """
    Vision Transformer with Task Tokens for 3rd Person View
    
    This backbone is designed for the 3rd person view in dual-view pose estimation.
    Unlike the ego view which requires fisheye undistortion, the 3rd view uses
    standard ViT with additional task tokens.
    
    Args:
        num_task_tokens (int): Number of learnable task tokens. Default: 6
        task_token_init_std (float): Std for task token initialization. Default: 0.02
        return_all_tokens (bool): If True, return all tokens including cls token.
                                  If False, return only patch tokens. Default: True
        **kwargs: Arguments passed to base ViT class
    
    Architecture:
        Input: 3rd view image (H, W, 3)
          ↓
        Patch Embedding → (B, N_patches, D)
          ↓
        Add cls token → (B, N_patches+1, D)
          ↓
        Add position embedding
          ↓
        Concatenate task tokens → (B, N_patches+1+N_task, D)
          ↓
        Transformer blocks (self-attention allows task tokens to query image features)
          ↓
        Separate image_tokens and task_tokens
          ↓
        Output: (image_tokens, task_tokens)
    
    Returns:
        image_tokens: (B, N_patches+1, D) - Image features with cls token
        task_tokens: (B, N_task, D) - Task-specific query features for pose
    
    Example:
        >>> # Configuration in config file
        >>> third_backbone = dict(
        >>>     type='VisionTransformerWithTaskTokens',
        >>>     img_size=(256, 256),
        >>>     patch_size=16,
        >>>     embed_dim=768,
        >>>     depth=12,
        >>>     num_heads=12,
        >>>     num_task_tokens=6,
        >>> )
    """
    
    def __init__(self,
                 num_task_tokens=6,
                 task_token_init_std=0.02,
                 return_all_tokens=True,
                 **kwargs):
        super().__init__(**kwargs)
        
        self.num_task_tokens = num_task_tokens
        self.return_all_tokens = return_all_tokens
        
        # Initialize learnable task tokens
        # Shape: (1, num_task_tokens, embed_dim)
        # These tokens will be expanded to batch size during forward pass
        self.task_tokens = nn.Parameter(
            torch.zeros(1, num_task_tokens, self.embed_dim)
        )
        
        # Initialize task tokens with truncated normal distribution
        trunc_normal_(self.task_tokens, std=task_token_init_std)
        
        # Note: We don't need to modify pos_embed since task tokens are
        # appended after position embedding is added
        
    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone.
        
        Args:
            pretrained (str, optional): Path to pre-trained weights.
                For ViT backbone, we can load ImageNet pretrained weights.
                Task tokens will be randomly initialized.
        """
        # Initialize base ViT weights (including patch_embed, pos_embed, transformer blocks)
        super().init_weights(pretrained)
        
        # Re-initialize task tokens after loading pretrained weights
        # to ensure they are not overwritten
        trunc_normal_(self.task_tokens, std=0.02)
        
        logger = logging.getLogger()
        logger.info(f'Initialized {self.num_task_tokens} task tokens with shape {self.task_tokens.shape}')
    
    def forward_features(self, x):
        """
        Forward pass through the transformer with task tokens.
        
        Args:
            x: Input image tensor (B, C, H, W)
        
        Returns:
            image_tokens: (B, N_patches+1, embed_dim) - Image features
            task_tokens: (B, num_task_tokens, embed_dim) - Task query features
        """
        B, C, H, W = x.shape
        
        # 1. Patch Embedding
        x, (Hp, Wp) = self.patch_embed(x)  # (B, N_patches, embed_dim)
        
        # 2. Add position embedding (base ViT adds cls token implicitly in pos_embed)
        if self.pos_embed is not None:
            # pos_embed includes cls token position at index 0
            # We add both cls token position and patch positions
            x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        
        # 3. Expand task tokens to batch size and concatenate
        # Original: (1, N_task, D) → Expanded: (B, N_task, D)
        task_tokens = self.task_tokens.expand(B, -1, -1)
        
        # Concatenate: [image_tokens (with cls), task_tokens]
        # Shape: (B, N_patches + N_task, embed_dim)
        x = torch.cat([x, task_tokens], dim=1)
        
        # 4. Pass through Transformer blocks
        # Self-attention allows task tokens to attend to image tokens and extract features
        for blk in self.blocks:
            if self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        # 5. Layer normalization
        x = self.last_norm(x)
        
        # 6. Separate image tokens and task tokens
        n_patches = self.patch_embed.num_patches  # Number of spatial patches
        image_tokens = x[:, :n_patches, :]        # (B, N_patches, D)
        task_tokens_out = x[:, n_patches:, :]     # (B, N_task, D)
        
        return image_tokens, task_tokens_out
    
    def forward(self, x):
        """
        Forward pass of the backbone.
        
        Args:
            x: Input image tensor (B, C, H, W)
        
        Returns:
            Tuple of (image_tokens, task_tokens)
            - image_tokens: (B, N_patches, embed_dim) for image features
            - task_tokens: (B, num_task_tokens, embed_dim) for pose queries
        """
        return self.forward_features(x)
    
    def get_task_tokens(self):
        """
        Get the current task token parameters.
        Useful for visualization and analysis.
        
        Returns:
            Task tokens tensor (1, num_task_tokens, embed_dim)
        """
        return self.task_tokens.data
    
    def extra_repr(self):
        """Extra information for model printing."""
        return (
            f'num_task_tokens={self.num_task_tokens}, '
            f'embed_dim={self.embed_dim}, '
            f'depth={self.depth}, '
            f'num_patches={self.patch_embed.num_patches}'
        )
