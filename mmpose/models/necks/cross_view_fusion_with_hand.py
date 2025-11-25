# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from ..builder import NECKS
from .cross_view_fusion import CrossViewFusion

@NECKS.register_module()
class CrossViewFusionWithHand(CrossViewFusion):
    """
    Cross-View Fusion Module with Hand Support
    
    Fuses features from ego-centric (POV), third-person views, AND hand crops.
    
    Input:
        ego_tokens: (B, N_ego, D)
        third_tokens: (B, N_3rd, D)
        left_hand_ego_tokens: (B, N_hand, D)
        left_hand_third_tokens: (B, N_hand, D)
        right_hand_ego_tokens: (B, N_hand, D)
        right_hand_third_tokens: (B, N_hand, D)
        task_tokens: (B, N_task, D)
    """
    
    def __init__(self,
                 embed_dim=768,
                 num_layers=3,
                 num_heads=12,
                 mlp_ratio=4.0,
                 dropout=0.1,
                 qkv_bias=True,
                 use_view_embedding=True,
                 norm_cfg=dict(type='LN', eps=1e-6),
                 init_cfg=None):
        super().__init__(embed_dim, num_layers, num_heads, mlp_ratio, dropout, 
                         qkv_bias, use_view_embedding, norm_cfg, init_cfg)
        
        if self.use_view_embedding:
            # Add embeddings for hand views
            self.left_hand_ego_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.left_hand_third_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.right_hand_ego_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.right_hand_third_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            
            nn.init.normal_(self.left_hand_ego_type_embed, std=0.02)
            nn.init.normal_(self.left_hand_third_type_embed, std=0.02)
            nn.init.normal_(self.right_hand_ego_type_embed, std=0.02)
            nn.init.normal_(self.right_hand_third_type_embed, std=0.02)
            
    def forward(self, ego_tokens, third_tokens, 
                left_hand_ego_tokens, left_hand_third_tokens,
                right_hand_ego_tokens, right_hand_third_tokens,
                task_tokens):
        
        B = ego_tokens.shape[0]
        
        # Add view embeddings
        if self.use_view_embedding:
            ego_tokens = ego_tokens + self.ego_type_embed
            third_tokens = third_tokens + self.third_type_embed
            task_tokens = task_tokens + self.task_type_embed
            
            left_hand_ego_tokens = left_hand_ego_tokens + self.left_hand_ego_type_embed
            left_hand_third_tokens = left_hand_third_tokens + self.left_hand_third_type_embed
            right_hand_ego_tokens = right_hand_ego_tokens + self.right_hand_ego_type_embed
            right_hand_third_tokens = right_hand_third_tokens + self.right_hand_third_type_embed
            
        # Concatenate all tokens
        # Order: [ego, third, lh_ego, lh_3rd, rh_ego, rh_3rd, task]
        all_tokens = torch.cat([
            ego_tokens, 
            third_tokens, 
            left_hand_ego_tokens, 
            left_hand_third_tokens,
            right_hand_ego_tokens, 
            right_hand_third_tokens,
            task_tokens
        ], dim=1)
        
        # Transformer Encoder
        fused_tokens = self.transformer(all_tokens)
        
        # Extract task tokens (last N_task tokens)
        num_task_tokens = task_tokens.shape[1]
        fused_task_tokens = fused_tokens[:, -num_task_tokens:, :]
        
        return fused_task_tokens
