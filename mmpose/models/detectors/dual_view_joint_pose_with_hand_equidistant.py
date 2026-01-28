# Copyright (c) OpenMMLab. All rights reserved.
"""
Dual-View Joint Pose Estimator with Hand Support and Equidistant Features

支持:
- BBox Embedding (3rd Human, 3rd Hand, Equidistant Hand)
- Gender处理 (IKNet + FK)
- 可见性过滤
"""
import torch
import torch.nn as nn
import numpy as np
from ..builder import POSENETS, build_backbone, build_neck, build_head
from .dual_view_joint_pose_with_hand import DualViewJointPoseWithHand


class BBoxEmbedding(nn.Module):
    """
    BBox Embedding Module using MLP.
    
    Maps bounding box coordinates to embedding space.
    """
    
    def __init__(self, input_dim, embed_dim=768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, embed_dim)
        )
        
    def forward(self, bbox):
        """
        Args:
            bbox: (B, input_dim) normalized bbox coordinates
        Returns:
            (B, embed_dim) embedding
        """
        return self.mlp(bbox)


@POSENETS.register_module()
class DualViewJointPoseWithHandEquidistant(DualViewJointPoseWithHand):
    """
    Dual-View Joint Pose Estimator with Equidistant Support
    
    Extends DualViewJointPoseWithHand with:
    1. BBox Embedding Modules:
       - 3rd Human BBox Embedding (4D → embed_dim)
       - 3rd Hand BBox Embedding (4D × 2 → embed_dim × 2)
       - Equidistant Hand BBox Embedding (7D × 2 → embed_dim × 2)
       
    2. Gender Support:
       - Pass gender to IKNet
       - Use correct SMPLX model for FK
       
    3. Visibility-based Masking:
       - Mask hand losses when visibility < threshold
    """
    
    def __init__(self,
                 pov_backbone,
                 third_backbone,
                 left_hand_ego_backbone,
                 left_hand_third_backbone,
                 right_hand_ego_backbone,
                 right_hand_third_backbone,
                 fusion_neck,
                 joint_head,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 task_tokens_cfg=None,
                 init_cfg=None,
                 # New Equidistant configs
                 bbox_embedding_cfg=None,
                 visibility_threshold=0.25):
        
        # Initialize parent
        super().__init__(
            pov_backbone, third_backbone,
            left_hand_ego_backbone, left_hand_third_backbone,
            right_hand_ego_backbone, right_hand_third_backbone,
            fusion_neck, joint_head,
            train_cfg, test_cfg, pretrained, task_tokens_cfg, init_cfg
        )
        
        self.visibility_threshold = visibility_threshold
        
        # ============================================================================
        # BBox Embedding Modules
        # ============================================================================
        bbox_cfg = bbox_embedding_cfg or {}
        embed_dim = bbox_cfg.get('embed_dim', 768)
        
        # 3rd Human BBox Embedding (4D: center_x, center_y, width, height)
        self.bbox_3rd_human_embed = BBoxEmbedding(
            input_dim=bbox_cfg.get('bbox_3rd_human_dim', 4),
            embed_dim=embed_dim
        )
        
        # 3rd Hand BBox Embedding (4D each)
        self.bbox_3rd_left_hand_embed = BBoxEmbedding(
            input_dim=bbox_cfg.get('bbox_3rd_hand_dim', 4),
            embed_dim=embed_dim
        )
        self.bbox_3rd_right_hand_embed = BBoxEmbedding(
            input_dim=bbox_cfg.get('bbox_3rd_hand_dim', 4),
            embed_dim=embed_dim
        )
        
        # Equidistant Hand BBox Embedding (7D: theta_c, phi_c, delta_theta, 
        #                                  delta_pixel_radial, delta_pixel_perp, r_center, cos_theta)
        self.bbox_equid_left_hand_embed = BBoxEmbedding(
            input_dim=bbox_cfg.get('bbox_equid_dim', 7),
            embed_dim=embed_dim
        )
        self.bbox_equid_right_hand_embed = BBoxEmbedding(
            input_dim=bbox_cfg.get('bbox_equid_dim', 7),
            embed_dim=embed_dim
        )
        
        # Projection layers to merge bbox embeddings with task tokens
        # Body: task_token + bbox_3rd_human_embed
        self.body_bbox_proj = nn.Linear(embed_dim * 2, embed_dim)
        
        # Hand: task_token + bbox_3rd_hand_embed + bbox_equid_hand_embed
        self.left_hand_bbox_proj = nn.Linear(embed_dim * 3, embed_dim)
        self.right_hand_bbox_proj = nn.Linear(embed_dim * 3, embed_dim)
        
    def init_weights(self, pretrained=None):
        """Initialize model weights."""
        super().init_weights(pretrained)
        
        # Initialize bbox embedding modules (only if they exist)
        # Note: This method might be called from parent's __init__ before our modules are created
        if hasattr(self, 'bbox_3rd_human_embed'):
            for module in [self.bbox_3rd_human_embed, self.bbox_3rd_left_hand_embed,
                          self.bbox_3rd_right_hand_embed, self.bbox_equid_left_hand_embed,
                          self.bbox_equid_right_hand_embed]:
                for m in module.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
            
            # Initialize projection layers
            for proj in [self.body_bbox_proj, self.left_hand_bbox_proj, self.right_hand_bbox_proj]:
                nn.init.xavier_uniform_(proj.weight)
                if proj.bias is not None:
                    nn.init.zeros_(proj.bias)

    def train_step(self, data_batch, optimizer, **kwargs):
        """Training step function with Equidistant support."""
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        left_hand_ego_img = data_batch['left_hand_ego_img']
        left_hand_third_img = data_batch['left_hand_third_img']
        right_hand_ego_img = data_batch['right_hand_ego_img']
        right_hand_third_img = data_batch['right_hand_third_img']
        
        # Visibility
        left_hand_vis_ego = data_batch.get('left_hand_visibility_ego', None)
        left_hand_vis_3rd = data_batch.get('left_hand_visibility_3rd', None)
        right_hand_vis_ego = data_batch.get('right_hand_visibility_ego', None)
        right_hand_vis_3rd = data_batch.get('right_hand_visibility_3rd', None)
        
        # Gender
        gender = data_batch.get('gender', None)
        
        # BBox data
        bbox_3rd_norm = data_batch.get('bbox_3rd_norm', None)
        left_hand_bbox_3rd_norm = data_batch.get('left_hand_bbox_3rd_norm', None)
        right_hand_bbox_3rd_norm = data_batch.get('right_hand_bbox_3rd_norm', None)
        bbox_ego_left_hand_equid = data_batch.get('bbox_ego_left_hand_equid', None)
        bbox_ego_right_hand_equid = data_batch.get('bbox_ego_right_hand_equid', None)
        
        # Reconstruct target dict
        target = {}
        for key in list(data_batch.keys()):
            if key.startswith('smplx_'):
                param_name = key.replace('smplx_', '')
                target[param_name] = data_batch[key]
        
        # Add 6D rotation targets
        for key in ['global_orient_6d', 'body_pose_6d', 'left_hand_pose_6d', 'right_hand_pose_6d']:
            if key in data_batch:
                target[key] = data_batch[key]
        
        target_weight = data_batch.get('smplx_params_weight', None)
        img_metas = data_batch.get('img_metas', None)
        
        # Forward pass
        losses = self.forward(
            pov_img, third_img,
            left_hand_ego_img, left_hand_third_img,
            right_hand_ego_img, right_hand_third_img,
            target=target,
            target_weight=target_weight,
            img_metas=img_metas,
            return_loss=True,
            left_hand_vis_ego=left_hand_vis_ego,
            left_hand_vis_3rd=left_hand_vis_3rd,
            right_hand_vis_ego=right_hand_vis_ego,
            right_hand_vis_3rd=right_hand_vis_3rd,
            gender=gender,
            bbox_3rd_norm=bbox_3rd_norm,
            left_hand_bbox_3rd_norm=left_hand_bbox_3rd_norm,
            right_hand_bbox_3rd_norm=right_hand_bbox_3rd_norm,
            bbox_ego_left_hand_equid=bbox_ego_left_hand_equid,
            bbox_ego_right_hand_equid=bbox_ego_right_hand_equid,
            data_batch=data_batch
        )
        
        # Parse losses
        loss, log_vars = self._parse_losses(losses)
        
        outputs = dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=len(img_metas) if img_metas else pov_img.size(0)
        )
        
        return outputs

    def forward_train(self, pov_img, third_img, 
                      left_hand_ego_img, left_hand_third_img,
                      right_hand_ego_img, right_hand_third_img,
                      target=None, target_weight=None, img_metas=None, **kwargs):
        
        # Extract kwargs
        left_hand_vis_ego = kwargs.get('left_hand_vis_ego', None)
        left_hand_vis_3rd = kwargs.get('left_hand_vis_3rd', None)
        right_hand_vis_ego = kwargs.get('right_hand_vis_ego', None)
        right_hand_vis_3rd = kwargs.get('right_hand_vis_3rd', None)
        data_batch = kwargs.get('data_batch', None)
        
        # BBox data
        bbox_3rd_norm = kwargs.get('bbox_3rd_norm', None)
        left_hand_bbox_3rd_norm = kwargs.get('left_hand_bbox_3rd_norm', None)
        right_hand_bbox_3rd_norm = kwargs.get('right_hand_bbox_3rd_norm', None)
        bbox_ego_left_hand_equid = kwargs.get('bbox_ego_left_hand_equid', None)
        bbox_ego_right_hand_equid = kwargs.get('bbox_ego_right_hand_equid', None)
        
        # Gender
        gender = kwargs.get('gender', None)
        
        # 1. POV stream
        pov_features = self._extract_tokens(self.pov_backbone, pov_img)
        
        # 2. 3rd stream (returns features + task tokens)
        third_features, task_tokens = self.third_backbone(third_img)
        
        # 3. Hand streams
        left_hand_ego_tokens = self._extract_tokens(self.left_hand_ego_backbone, left_hand_ego_img)
        left_hand_third_tokens = self._extract_tokens(self.left_hand_third_backbone, left_hand_third_img)
        right_hand_ego_tokens = self._extract_tokens(self.right_hand_ego_backbone, right_hand_ego_img)
        right_hand_third_tokens = self._extract_tokens(self.right_hand_third_backbone, right_hand_third_img)
        
        # ============================================================================
        # 4. BBox Embeddings
        # ============================================================================
        B = pov_img.shape[0]
        device = pov_img.device
        
        # 3rd Human BBox
        if bbox_3rd_norm is not None:
            bbox_3rd_human_emb = self.bbox_3rd_human_embed(bbox_3rd_norm)  # (B, embed_dim)
        else:
            bbox_3rd_human_emb = torch.zeros(B, 768, device=device)
            
        # 3rd Hand BBox
        if left_hand_bbox_3rd_norm is not None:
            bbox_3rd_lh_emb = self.bbox_3rd_left_hand_embed(left_hand_bbox_3rd_norm)
        else:
            bbox_3rd_lh_emb = torch.zeros(B, 768, device=device)
            
        if right_hand_bbox_3rd_norm is not None:
            bbox_3rd_rh_emb = self.bbox_3rd_right_hand_embed(right_hand_bbox_3rd_norm)
        else:
            bbox_3rd_rh_emb = torch.zeros(B, 768, device=device)
            
        # Equidistant Hand BBox
        if bbox_ego_left_hand_equid is not None:
            bbox_equid_lh_emb = self.bbox_equid_left_hand_embed(bbox_ego_left_hand_equid)
        else:
            bbox_equid_lh_emb = torch.zeros(B, 768, device=device)
            
        if bbox_ego_right_hand_equid is not None:
            bbox_equid_rh_emb = self.bbox_equid_right_hand_embed(bbox_ego_right_hand_equid)
        else:
            bbox_equid_rh_emb = torch.zeros(B, 768, device=device)
        
        # ============================================================================
        # 5. Hierarchical Cross-view fusion with BBox Embeddings
        # ============================================================================
        
        # 5.1 Body Fusion (Global)
        fused_task_tokens_body = self.fusion_neck_body(
            pov_features, third_features, task_tokens
        )
        
        shape_token = fused_task_tokens_body[:, 0:1]  # (B, 1, D)
        body_token = fused_task_tokens_body[:, 1:2]   # (B, 1, D)
        
        # Add bbox embedding to body token
        body_token_flat = body_token.squeeze(1)  # (B, D)
        body_token_with_bbox = self.body_bbox_proj(
            torch.cat([body_token_flat, bbox_3rd_human_emb], dim=-1)
        )  # (B, D)
        body_token = body_token_with_bbox.unsqueeze(1)  # (B, 1, D)
        
        # Prepare learnable hand tokens
        l_hand_token_init = self.left_hand_token.expand(B, -1, -1)
        r_hand_token_init = self.right_hand_token.expand(B, -1, -1)
        
        # 5.2 Left Hand Fusion
        lh_task_input = torch.cat([l_hand_token_init, body_token.detach()], dim=1)
        fused_lh_tokens = self.fusion_neck_left_hand(
            left_hand_ego_tokens, left_hand_third_tokens, lh_task_input,
            ego_visibility=left_hand_vis_ego,
            third_visibility=left_hand_vis_3rd
        )
        l_hand_token_final = fused_lh_tokens[:, 0:1]  # (B, 1, D)
        
        # Add bbox embeddings to left hand token
        l_hand_token_flat = l_hand_token_final.squeeze(1)  # (B, D)
        l_hand_token_with_bbox = self.left_hand_bbox_proj(
            torch.cat([l_hand_token_flat, bbox_3rd_lh_emb, bbox_equid_lh_emb], dim=-1)
        )
        l_hand_token_final = l_hand_token_with_bbox.unsqueeze(1)
        
        # 5.3 Right Hand Fusion
        rh_task_input = torch.cat([r_hand_token_init, body_token.detach()], dim=1)
        fused_rh_tokens = self.fusion_neck_right_hand(
            right_hand_ego_tokens, right_hand_third_tokens, rh_task_input,
            ego_visibility=right_hand_vis_ego,
            third_visibility=right_hand_vis_3rd
        )
        r_hand_token_final = fused_rh_tokens[:, 0:1]
        
        # Add bbox embeddings to right hand token
        r_hand_token_flat = r_hand_token_final.squeeze(1)
        r_hand_token_with_bbox = self.right_hand_bbox_proj(
            torch.cat([r_hand_token_flat, bbox_3rd_rh_emb, bbox_equid_rh_emb], dim=-1)
        )
        r_hand_token_final = r_hand_token_with_bbox.unsqueeze(1)
        
        # 5.4 Reassemble
        fused_task_tokens = torch.cat([
            shape_token, 
            body_token, 
            l_hand_token_final, 
            r_hand_token_final
        ], dim=1)
        
        # ============================================================================
        # 6. Extract GT
        # ============================================================================
        target_joints_3d_body = None
        target_joints_3d_left_hand = None
        target_joints_3d_right_hand = None
        
        if data_batch is not None:
            if 'smplx_body_joints' in data_batch:
                target_joints_3d_body = data_batch['smplx_body_joints']
            if 'left_hand_local_joints' in data_batch:
                target_joints_3d_left_hand = data_batch['left_hand_local_joints']
            if 'right_hand_local_joints' in data_batch:
                target_joints_3d_right_hand = data_batch['right_hand_local_joints']
        
        # Fallback to img_metas
        if target_joints_3d_body is None and img_metas is not None:
            if hasattr(img_metas, 'data'):
                img_metas = img_metas.data
            
            if isinstance(img_metas, list) and len(img_metas) > 0:
                if 'smplx_body_joints' in img_metas[0]:
                    body_list = [meta['smplx_body_joints'] for meta in img_metas]
                    target_joints_3d_body = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in body_list
                    ]).to(pov_img.device)
                
                if 'left_hand_local_joints' in img_metas[0]:
                    left_hand_list = [meta['left_hand_local_joints'] for meta in img_metas]
                    target_joints_3d_left_hand = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in left_hand_list
                    ]).to(pov_img.device)
                
                if 'right_hand_local_joints' in img_metas[0]:
                    right_hand_list = [meta['right_hand_local_joints'] for meta in img_metas]
                    target_joints_3d_right_hand = torch.stack([
                        torch.from_numpy(j).float() if isinstance(j, np.ndarray) else j 
                        for j in right_hand_list
                    ]).to(pov_img.device)
        
        # ============================================================================
        # 7. Compute losses with visibility masking
        # ============================================================================
        # Compute visibility masks
        left_hand_mask = None
        right_hand_mask = None
        
        if left_hand_vis_ego is not None and left_hand_vis_3rd is not None:
            # Use max visibility across views
            max_lh_vis = torch.max(left_hand_vis_ego, left_hand_vis_3rd)
            left_hand_mask = (max_lh_vis >= self.visibility_threshold).float()
            
        if right_hand_vis_ego is not None and right_hand_vis_3rd is not None:
            max_rh_vis = torch.max(right_hand_vis_ego, right_hand_vis_3rd)
            right_hand_mask = (max_rh_vis >= self.visibility_threshold).float()
        
        # Forward through head with gender support
        output = self.joint_head(fused_task_tokens, gender=gender)
        
        # Get losses with gender and visibility mask
        losses = self.joint_head.get_loss(
            output,
            target,
            target_weight,
            target_joints_3d_body=target_joints_3d_body,
            target_joints_3d_left_hand=target_joints_3d_left_hand,
            target_joints_3d_right_hand=target_joints_3d_right_hand,
            gender=gender,
            left_hand_mask=left_hand_mask,
            right_hand_mask=right_hand_mask
        )
        
        return losses

    def forward_test(self, pov_img, third_img, 
                     left_hand_ego_img, left_hand_third_img,
                     right_hand_ego_img, right_hand_third_img,
                     img_metas=None, **kwargs):
        
        # Extract kwargs
        left_hand_vis_ego = kwargs.get('left_hand_vis_ego', None)
        left_hand_vis_3rd = kwargs.get('left_hand_vis_3rd', None)
        right_hand_vis_ego = kwargs.get('right_hand_vis_ego', None)
        right_hand_vis_3rd = kwargs.get('right_hand_vis_3rd', None)
        
        # BBox data
        bbox_3rd_norm = kwargs.get('bbox_3rd_norm', None)
        left_hand_bbox_3rd_norm = kwargs.get('left_hand_bbox_3rd_norm', None)
        right_hand_bbox_3rd_norm = kwargs.get('right_hand_bbox_3rd_norm', None)
        bbox_ego_left_hand_equid = kwargs.get('bbox_ego_left_hand_equid', None)
        bbox_ego_right_hand_equid = kwargs.get('bbox_ego_right_hand_equid', None)
        
        # 1. Extract features
        pov_features = self._extract_tokens(self.pov_backbone, pov_img)
        third_features, task_tokens = self.third_backbone(third_img)
        
        left_hand_ego_tokens = self._extract_tokens(self.left_hand_ego_backbone, left_hand_ego_img)
        left_hand_third_tokens = self._extract_tokens(self.left_hand_third_backbone, left_hand_third_img)
        right_hand_ego_tokens = self._extract_tokens(self.right_hand_ego_backbone, right_hand_ego_img)
        right_hand_third_tokens = self._extract_tokens(self.right_hand_third_backbone, right_hand_third_img)
        
        # 2. BBox Embeddings
        B = pov_img.shape[0]
        device = pov_img.device
        
        if bbox_3rd_norm is not None:
            bbox_3rd_human_emb = self.bbox_3rd_human_embed(bbox_3rd_norm)
        else:
            bbox_3rd_human_emb = torch.zeros(B, 768, device=device)
            
        if left_hand_bbox_3rd_norm is not None:
            bbox_3rd_lh_emb = self.bbox_3rd_left_hand_embed(left_hand_bbox_3rd_norm)
        else:
            bbox_3rd_lh_emb = torch.zeros(B, 768, device=device)
            
        if right_hand_bbox_3rd_norm is not None:
            bbox_3rd_rh_emb = self.bbox_3rd_right_hand_embed(right_hand_bbox_3rd_norm)
        else:
            bbox_3rd_rh_emb = torch.zeros(B, 768, device=device)
            
        if bbox_ego_left_hand_equid is not None:
            bbox_equid_lh_emb = self.bbox_equid_left_hand_embed(bbox_ego_left_hand_equid)
        else:
            bbox_equid_lh_emb = torch.zeros(B, 768, device=device)
            
        if bbox_ego_right_hand_equid is not None:
            bbox_equid_rh_emb = self.bbox_equid_right_hand_embed(bbox_ego_right_hand_equid)
        else:
            bbox_equid_rh_emb = torch.zeros(B, 768, device=device)
        
        # 3. Hierarchical Cross-view fusion
        fused_task_tokens_body = self.fusion_neck_body(
            pov_features, third_features, task_tokens
        )
        
        shape_token = fused_task_tokens_body[:, 0:1]
        body_token = fused_task_tokens_body[:, 1:2]
        
        # Add bbox to body
        body_token_flat = body_token.squeeze(1)
        body_token_with_bbox = self.body_bbox_proj(
            torch.cat([body_token_flat, bbox_3rd_human_emb], dim=-1)
        )
        body_token = body_token_with_bbox.unsqueeze(1)
        
        l_hand_token_init = self.left_hand_token.expand(B, -1, -1)
        r_hand_token_init = self.right_hand_token.expand(B, -1, -1)
        
        # Left Hand
        lh_task_input = torch.cat([l_hand_token_init, body_token.detach()], dim=1)
        fused_lh_tokens = self.fusion_neck_left_hand(
            left_hand_ego_tokens, left_hand_third_tokens, lh_task_input,
            ego_visibility=left_hand_vis_ego,
            third_visibility=left_hand_vis_3rd
        )
        l_hand_token_final = fused_lh_tokens[:, 0:1]
        
        l_hand_token_flat = l_hand_token_final.squeeze(1)
        l_hand_token_with_bbox = self.left_hand_bbox_proj(
            torch.cat([l_hand_token_flat, bbox_3rd_lh_emb, bbox_equid_lh_emb], dim=-1)
        )
        l_hand_token_final = l_hand_token_with_bbox.unsqueeze(1)
        
        # Right Hand
        rh_task_input = torch.cat([r_hand_token_init, body_token.detach()], dim=1)
        fused_rh_tokens = self.fusion_neck_right_hand(
            right_hand_ego_tokens, right_hand_third_tokens, rh_task_input,
            ego_visibility=right_hand_vis_ego,
            third_visibility=right_hand_vis_3rd
        )
        r_hand_token_final = fused_rh_tokens[:, 0:1]
        
        r_hand_token_flat = r_hand_token_final.squeeze(1)
        r_hand_token_with_bbox = self.right_hand_bbox_proj(
            torch.cat([r_hand_token_flat, bbox_3rd_rh_emb, bbox_equid_rh_emb], dim=-1)
        )
        r_hand_token_final = r_hand_token_with_bbox.unsqueeze(1)
        
        # Reassemble
        fused_task_tokens = torch.cat([
            shape_token, 
            body_token, 
            l_hand_token_final, 
            r_hand_token_final
        ], dim=1)
        
        # 4. Predict with gender support
        gender = kwargs.get('gender', None)
        output = self.joint_head(fused_task_tokens, gender=gender)
        
        # 5. Format results
        results = {}
        results['batch_size'] = B
        
        if 'body_joints_3d' in output:
            results['keypoints_3d_body'] = output['body_joints_3d'].cpu().numpy()
            
        if 'left_hand_joints_3d' in output:
            results['keypoints_3d_left_hand'] = output['left_hand_joints_3d'].cpu().numpy()
            
        if 'right_hand_joints_3d' in output:
            results['keypoints_3d_right_hand'] = output['right_hand_joints_3d'].cpu().numpy()
            
        if 'shape' in output:
            results['smplx_params'] = {
                'shape': output['shape'].cpu().numpy()
            }

        if 'pred_body_rot' in output:
            results['pred_body_rot'] = output['pred_body_rot'].cpu().numpy()
        if 'pred_lhand_rot' in output:
            results['pred_lhand_rot'] = output['pred_lhand_rot'].cpu().numpy()
        if 'pred_rhand_rot' in output:
            results['pred_rhand_rot'] = output['pred_rhand_rot'].cpu().numpy()
        
        # ⭐⭐⭐ Extract GT joints for evaluation ⭐⭐⭐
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
                
                # GT SMPLX params (for rotation evaluation)
                if 'smplx_params' in img_metas[0]:
                    gt_smplx_batch = {}
                    keys = img_metas[0]['smplx_params'].keys()
                    for k in keys:
                        vals = [meta['smplx_params'][k] for meta in img_metas]
                        gt_smplx_batch[k] = np.stack([
                            v if isinstance(v, np.ndarray) else v.cpu().numpy()
                            for v in vals
                        ])
                    results['smplx_params_gt'] = gt_smplx_batch

                # GT 6D Rotations (from PKL, matching training)
                if 'global_orient_6d' in img_metas[0]:
                    vals = [meta['global_orient_6d'] for meta in img_metas]
                    results['global_orient_6d_gt'] = np.stack([
                        v if isinstance(v, np.ndarray) else v.cpu().numpy()
                        for v in vals
                    ])
                
                if 'body_pose_6d' in img_metas[0]:
                    vals = [meta['body_pose_6d'] for meta in img_metas]
                    results['body_pose_6d_gt'] = np.stack([
                        v if isinstance(v, np.ndarray) else v.cpu().numpy()
                        for v in vals
                    ])

                # Add image paths
                results['pov_image_paths'] = [
                    meta.get('pov_image_file', '') for meta in img_metas
                ]
                results['third_image_paths'] = [
                    meta.get('third_image_file', '') for meta in img_metas
                ]
            
        return results
