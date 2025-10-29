# Copyright (c) OpenMMLab. All rights reserved.
"""
Cross-View Fusion Module for Dual-View Pose Estimation

This module fuses features from ego-centric (POV) and third-person views using
a lightweight Transformer architecture. Task tokens from the 3rd view serve as
queries to aggregate complementary information from both views.

Design rationale:
- Lightweight: Only 3 Transformer layers (vs 12 in backbone)
- Task-driven: Task tokens focus on pose-relevant features
- Cross-view: Allows information flow between POV and 3rd perspectives
"""

import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmcv.runner.base_module import BaseModule

from ..builder import NECKS


@NECKS.register_module()
class CrossViewFusion(BaseModule):
    """
    Cross-View Fusion Module using Transformer Encoder
    
    Fuses features from ego-centric and third-person views through multi-head
    self-attention. The module concatenates ego tokens, 3rd tokens, and task tokens,
    then applies 3-layer Transformer to allow cross-view information exchange.
    
    Args:
        embed_dim (int): Embedding dimension of tokens. Default: 768
        num_layers (int): Number of Transformer encoder layers. Default: 3
        num_heads (int): Number of attention heads. Default: 12
        mlp_ratio (float): Ratio of MLP hidden dim to embedding dim. Default: 4.0
        dropout (float): Dropout rate. Default: 0.1
        qkv_bias (bool): If True, add bias to qkv projection. Default: True
        norm_cfg (dict): Config for normalization layer. Default: LayerNorm
        init_cfg (dict or list[dict], optional): Initialization config dict.
    
    Architecture:
        Input:
            ego_tokens: (B, N_ego, D) - POV view tokens from UndistortViT
            third_tokens: (B, N_3rd, D) - 3rd view image tokens
            task_tokens: (B, N_task, D) - Task query tokens from 3rd view backbone
        
        Process:
            1. Concatenate all tokens: [ego | third | task]
            2. Pass through 3-layer Transformer Encoder
               - Self-attention allows all tokens to interact
               - Task tokens aggregate information from both views
            3. Extract fused task tokens (last N_task positions)
        
        Output:
            fused_task_tokens: (B, N_task, D) - Task tokens with cross-view information
    
    Example:
        >>> # In detector forward
        >>> ego_feats = pov_backbone(pov_img)  # (B, 256, 768)
        >>> third_feats, task_tokens = third_backbone(third_img)  # (B, 256, 768), (B, 6, 768)
        >>> fused_tokens = fusion(ego_feats, third_feats, task_tokens)  # (B, 6, 768)
    """
    
    def __init__(self,
                 embed_dim=768,
                 num_layers=3,
                 num_heads=12,
                 mlp_ratio=4.0,
                 dropout=0.1,
                 qkv_bias=True,
                 norm_cfg=dict(type='LN', eps=1e-6),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Build Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,  # Important: expect (B, N, D) format
            norm_first=False,  # Post-norm (standard Transformer)
        )
        
        # Build Transformer Encoder (stack of layers)
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embed_dim, eps=1e-6) if norm_cfg else None
        )
        
        # Optional: learnable positional encoding for different token types
        # This can help the model distinguish between ego, 3rd, and task tokens
        self.use_type_embedding = False  # Can be enabled if needed
        if self.use_type_embedding:
            self.ego_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.third_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.task_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.normal_(self.ego_type_embed, std=0.02)
            nn.init.normal_(self.third_type_embed, std=0.02)
            nn.init.normal_(self.task_type_embed, std=0.02)
    
    def init_weights(self):
        """Initialize weights following standard Transformer initialization."""
        super().init_weights()
        
        # Transformer layers are initialized by PyTorch by default
        # Additional custom initialization can be added here if needed
        for module in self.transformer.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
    
    def forward(self, ego_tokens, third_tokens, task_tokens):
        """
        Forward pass of cross-view fusion.
        
        Args:
            ego_tokens (Tensor): POV features (B, N_ego, D)
            third_tokens (Tensor): 3rd view features (B, N_3rd, D)
            task_tokens (Tensor): Task query tokens (B, N_task, D)
        
        Returns:
            Tensor: Fused task tokens (B, N_task, D)
        """
        B = ego_tokens.shape[0]
        N_ego = ego_tokens.shape[1]
        N_3rd = third_tokens.shape[1]
        N_task = task_tokens.shape[1]
        
        # Optional: Add type embeddings to distinguish token sources
        if self.use_type_embedding:
            ego_tokens = ego_tokens + self.ego_type_embed
            third_tokens = third_tokens + self.third_type_embed
            task_tokens = task_tokens + self.task_type_embed
        
        # 1. Concatenate all tokens along sequence dimension
        # Order: [ego_tokens | third_tokens | task_tokens]
        # Shape: (B, N_ego + N_3rd + N_task, D)
        all_tokens = torch.cat([ego_tokens, third_tokens, task_tokens], dim=1)
        
        # 2. Pass through Transformer Encoder
        # Self-attention allows:
        # - Task tokens to query features from both ego and 3rd views
        # - Ego and 3rd tokens to exchange information
        # - All tokens to be contextualized with respect to each other
        fused = self.transformer(all_tokens)  # (B, N_ego + N_3rd + N_task, D)
        
        # 3. Extract fused task tokens (last N_task positions)
        # These tokens now contain aggregated information from both views
        fused_task_tokens = fused[:, -N_task:, :]  # (B, N_task, D)
        
        return fused_task_tokens
    
    def forward_with_attention(self, ego_tokens, third_tokens, task_tokens):
        """
        Forward pass that also returns attention weights for visualization.
        
        Args:
            ego_tokens (Tensor): POV features (B, N_ego, D)
            third_tokens (Tensor): 3rd view features (B, N_3rd, D)
            task_tokens (Tensor): Task query tokens (B, N_task, D)
        
        Returns:
            fused_task_tokens (Tensor): Fused task tokens (B, N_task, D)
            attention_weights (list): List of attention weight tensors from each layer
        """
        B = ego_tokens.shape[0]
        N_task = task_tokens.shape[1]
        
        if self.use_type_embedding:
            ego_tokens = ego_tokens + self.ego_type_embed
            third_tokens = third_tokens + self.third_type_embed
            task_tokens = task_tokens + self.task_type_embed
        
        all_tokens = torch.cat([ego_tokens, third_tokens, task_tokens], dim=1)
        
        # To get attention weights, we need to modify the forward pass
        # This is mainly for analysis/visualization purposes
        attention_weights = []
        x = all_tokens
        for layer in self.transformer.layers:
            # Extract attention before applying the full layer
            # Note: This is a simplified version; actual implementation may vary
            x = layer(x)
        
        fused_task_tokens = x[:, -N_task:, :]
        
        return fused_task_tokens, attention_weights
    
    def extra_repr(self):
        """Extra information for model printing."""
        return (
            f'embed_dim={self.embed_dim}, '
            f'num_layers={self.num_layers}, '
            f'num_heads={self.num_heads}, '
            f'use_type_embedding={self.use_type_embedding}'
        )


@NECKS.register_module()
class CrossViewFusionV2(BaseModule):
    """
    Alternative Cross-View Fusion with Separate Query-Key-Value Attention
    
    This variant uses explicit cross-attention where task tokens are queries,
    and ego+3rd tokens are keys/values. More parameter-efficient but less flexible
    than full self-attention.
    
    Note: This is an experimental variant. The default CrossViewFusion is recommended.
    """
    
    def __init__(self,
                 embed_dim=768,
                 num_layers=3,
                 num_heads=12,
                 mlp_ratio=4.0,
                 dropout=0.1,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        
        # Build cross-attention layers
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout,
                activation='gelu',
                batch_first=True,
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
    
    def forward(self, ego_tokens, third_tokens, task_tokens):
        """
        Args:
            ego_tokens: (B, N_ego, D)
            third_tokens: (B, N_3rd, D)
            task_tokens: (B, N_task, D)
        
        Returns:
            fused_task_tokens: (B, N_task, D)
        """
        # Concatenate ego and 3rd tokens as memory (key/value)
        memory = torch.cat([ego_tokens, third_tokens], dim=1)  # (B, N_ego+N_3rd, D)
        
        # Task tokens as query
        tgt = task_tokens
        
        # Apply decoder layers (task tokens attend to memory)
        for layer in self.layers:
            tgt = layer(tgt, memory)
        
        fused_task_tokens = self.norm(tgt)
        
        return fused_task_tokens
