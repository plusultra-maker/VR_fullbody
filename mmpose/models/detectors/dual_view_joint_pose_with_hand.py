# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import numpy as np
from ..builder import POSENETS, build_backbone, build_neck, build_head
from .dual_view_joint_pose import DualViewJointPose

@POSENETS.register_module()
class DualViewJointPoseWithHand(DualViewJointPose):
    """
    Dual-View Joint Pose Estimator with Hand Support
    
    Adds specific ViT backbones for hand crops from both views.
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
                 init_cfg=None):
        
        # Initialize parent (builds pov, third, fusion, head)
        super().__init__(pov_backbone, third_backbone, fusion_neck, joint_head, 
                         train_cfg, test_cfg, pretrained, task_tokens_cfg, init_cfg)
        
        # ⭐ Refactor Fusion: Split into 3 parts (Body, Left Hand, Right Hand)
        # Rename the one created by super() to be the body fusion
        self.fusion_neck_body = self.fusion_neck
        del self.fusion_neck
        
        # Build separate fusion necks for hands (using same config)
        import copy
        fusion_cfg = copy.deepcopy(fusion_neck)
        self.fusion_neck_left_hand = build_neck(fusion_cfg)
        self.fusion_neck_right_hand = build_neck(fusion_cfg)
        
        # Initialize weights for new fusion necks
        if hasattr(self.fusion_neck_left_hand, 'init_weights'):
            self.fusion_neck_left_hand.init_weights()
        if hasattr(self.fusion_neck_right_hand, 'init_weights'):
            self.fusion_neck_right_hand.init_weights()
        
        # Build Hand Backbones
        self.left_hand_ego_backbone = build_backbone(left_hand_ego_backbone)
        self.left_hand_third_backbone = build_backbone(left_hand_third_backbone)
        self.right_hand_ego_backbone = build_backbone(right_hand_ego_backbone)
        self.right_hand_third_backbone = build_backbone(right_hand_third_backbone)
        
        # Re-initialize weights for hand backbones if pretrained is provided
        self.init_hand_weights(pretrained)

        # ⭐ v2: Learnable Hand Task Tokens (initialized here instead of backbone)
        # Get embed_dim from fusion_neck if available, else default to 768
        token_dim = 768
        if hasattr(self.fusion_neck_body, 'embed_dim'):
            token_dim = self.fusion_neck_body.embed_dim
            
        self.left_hand_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.right_hand_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        nn.init.normal_(self.left_hand_token, std=0.02)
        nn.init.normal_(self.right_hand_token, std=0.02)

    def init_weights(self, pretrained=None):
        """Initialize model weights."""
        # Initialize POV backbone
        if hasattr(self, 'pov_backbone'):
            if isinstance(pretrained, dict) and 'pov_backbone' in pretrained:
                self.pov_backbone.init_weights(pretrained['pov_backbone'])
            else:
                self.pov_backbone.init_weights(pretrained)
        
        # Initialize 3rd backbone
        if hasattr(self, 'third_backbone'):
            if isinstance(pretrained, dict) and 'third_backbone' in pretrained:
                self.third_backbone.init_weights(pretrained['third_backbone'])
            else:
                self.third_backbone.init_weights(None)
            
        # Initialize Hand Backbones (only if they exist)
        if hasattr(self, 'left_hand_ego_backbone'):
            self.init_hand_weights(pretrained)
        
        # Initialize Fusion Necks
        # Handle original fusion_neck (during super init)
        if hasattr(self, 'fusion_neck') and hasattr(self.fusion_neck, 'init_weights'):
            self.fusion_neck.init_weights()
            
        # Handle split fusion necks
        if hasattr(self, 'fusion_neck_body') and hasattr(self.fusion_neck_body, 'init_weights'):
            self.fusion_neck_body.init_weights()
        if hasattr(self, 'fusion_neck_left_hand') and hasattr(self.fusion_neck_left_hand, 'init_weights'):
            self.fusion_neck_left_hand.init_weights()
        if hasattr(self, 'fusion_neck_right_hand') and hasattr(self.fusion_neck_right_hand, 'init_weights'):
            self.fusion_neck_right_hand.init_weights()
            
        # Initialize Head
        if hasattr(self, 'joint_head') and hasattr(self.joint_head, 'init_weights'):
            self.joint_head.init_weights()
        
    def train_step(self, data_batch, optimizer, **kwargs):
        """Training step function."""
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        left_hand_ego_img = data_batch['left_hand_ego_img']
        left_hand_third_img = data_batch['left_hand_third_img']
        right_hand_ego_img = data_batch['right_hand_ego_img']
        right_hand_third_img = data_batch['right_hand_third_img']
        
        # Extract visibility if available
        left_hand_vis_ego = data_batch.get('left_hand_visibility_ego', None)
        left_hand_vis_3rd = data_batch.get('left_hand_visibility_3rd', None)
        right_hand_vis_ego = data_batch.get('right_hand_visibility_ego', None)
        right_hand_vis_3rd = data_batch.get('right_hand_visibility_3rd', None)
        
        # Reconstruct target dict
        target = {}
        for key in list(data_batch.keys()):
            if key.startswith('smplx_'):
                param_name = key.replace('smplx_', '')
                target[param_name] = data_batch[key]
        
        # Add 6D rotation targets if available
        if 'global_orient_6d' in data_batch:
            target['global_orient_6d'] = data_batch['global_orient_6d']
        if 'body_pose_6d' in data_batch:
            target['body_pose_6d'] = data_batch['body_pose_6d']
        if 'left_hand_pose_6d' in data_batch:
            target['left_hand_pose_6d'] = data_batch['left_hand_pose_6d']
        if 'right_hand_pose_6d' in data_batch:
            target['right_hand_pose_6d'] = data_batch['right_hand_pose_6d']
        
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
            # Pass raw data_batch to forward to extract joint GTs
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
    
    def val_step(self, data_batch, optimizer=None, **kwargs):
        """Validation step function."""
        pov_img = data_batch['pov_img']
        third_img = data_batch['third_img']
        left_hand_ego_img = data_batch['left_hand_ego_img']
        left_hand_third_img = data_batch['left_hand_third_img']
        right_hand_ego_img = data_batch['right_hand_ego_img']
        right_hand_third_img = data_batch['right_hand_third_img']
        
        # Extract visibility if available
        left_hand_vis_ego = data_batch.get('left_hand_visibility_ego', None)
        left_hand_vis_3rd = data_batch.get('left_hand_visibility_3rd', None)
        right_hand_vis_ego = data_batch.get('right_hand_visibility_ego', None)
        right_hand_vis_3rd = data_batch.get('right_hand_visibility_3rd', None)
        
        img_metas = data_batch.get('img_metas', None)
        
        # Reconstruct target dict
        target = {}
        for key in list(data_batch.keys()):
            if key.startswith('smplx_'):
                param_name = key.replace('smplx_', '')
                target[param_name] = data_batch[key]

        # Add 6D rotation targets if available
        if 'global_orient_6d' in data_batch:
            target['global_orient_6d'] = data_batch['global_orient_6d']
        if 'body_pose_6d' in data_batch:
            target['body_pose_6d'] = data_batch['body_pose_6d']
        if 'left_hand_pose_6d' in data_batch:
            target['left_hand_pose_6d'] = data_batch['left_hand_pose_6d']
        if 'right_hand_pose_6d' in data_batch:
            target['right_hand_pose_6d'] = data_batch['right_hand_pose_6d']
        
        target_weight = data_batch.get('smplx_params_weight', None)
        
        # 1. Compute losses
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
            right_hand_vis_3rd=right_hand_vis_3rd
        )
        
        # 2. Get predictions
        with torch.no_grad():
            results = self.forward(
                pov_img, third_img,
                left_hand_ego_img, left_hand_third_img,
                right_hand_ego_img, right_hand_third_img,
                img_metas=img_metas,
                return_loss=False,
                left_hand_vis_ego=left_hand_vis_ego,
                left_hand_vis_3rd=left_hand_vis_3rd,
                right_hand_vis_ego=right_hand_vis_ego,
                right_hand_vis_3rd=right_hand_vis_3rd
            )
        
        # 3. Parse losses and add to results
        loss, log_vars = self._parse_losses(losses)
        results['loss'] = loss
        results['log_vars'] = log_vars
        results['num_samples'] = len(img_metas) if img_metas else pov_img.size(0)
        
        return results

    def init_hand_weights(self, pretrained=None):
        if isinstance(pretrained, dict):
            if 'left_hand_ego_backbone' in pretrained:
                self.left_hand_ego_backbone.init_weights(pretrained['left_hand_ego_backbone'])
            if 'left_hand_third_backbone' in pretrained:
                self.left_hand_third_backbone.init_weights(pretrained['left_hand_third_backbone'])
            if 'right_hand_ego_backbone' in pretrained:
                self.right_hand_ego_backbone.init_weights(pretrained['right_hand_ego_backbone'])
            if 'right_hand_third_backbone' in pretrained:
                self.right_hand_third_backbone.init_weights(pretrained['right_hand_third_backbone'])
        
    def forward(self,
                pov_img,
                third_img,
                left_hand_ego_img,
                left_hand_third_img,
                right_hand_ego_img,
                right_hand_third_img,
                target=None,
                target_weight=None,
                img_metas=None,
                return_loss=True,
                **kwargs):
        
        if return_loss:
            return self.forward_train(pov_img, third_img, 
                                      left_hand_ego_img, left_hand_third_img,
                                      right_hand_ego_img, right_hand_third_img,
                                      target, target_weight, img_metas)
        else:
            return self.forward_test(pov_img, third_img, 
                                     left_hand_ego_img, left_hand_third_img,
                                     right_hand_ego_img, right_hand_third_img,
                                     img_metas)

    def _extract_tokens(self, backbone, img):
        features = backbone(img)
        if isinstance(features, tuple):
            features = features[0]
        if len(features.shape) == 4:
            B, D, H, W = features.shape
            features = features.flatten(2).transpose(1, 2)
        return features

    def forward_train(self, pov_img, third_img, 
                      left_hand_ego_img, left_hand_third_img,
                      right_hand_ego_img, right_hand_third_img,
                      target=None, target_weight=None, img_metas=None, **kwargs):
        
        # Extract visibility from kwargs
        left_hand_vis_ego = kwargs.get('left_hand_vis_ego', None)
        left_hand_vis_3rd = kwargs.get('left_hand_vis_3rd', None)
        right_hand_vis_ego = kwargs.get('right_hand_vis_ego', None)
        right_hand_vis_3rd = kwargs.get('right_hand_vis_3rd', None)
        data_batch = kwargs.get('data_batch', None)
        
        # 1. POV stream
        pov_features = self._extract_tokens(self.pov_backbone, pov_img)
        
        # 2. 3rd stream (returns features + task tokens)
        third_features, task_tokens = self.third_backbone(third_img)
        
        # 3. Hand streams
        left_hand_ego_tokens = self._extract_tokens(self.left_hand_ego_backbone, left_hand_ego_img)
        left_hand_third_tokens = self._extract_tokens(self.left_hand_third_backbone, left_hand_third_img)
        right_hand_ego_tokens = self._extract_tokens(self.right_hand_ego_backbone, right_hand_ego_img)
        right_hand_third_tokens = self._extract_tokens(self.right_hand_third_backbone, right_hand_third_img)
        
        # 4. Hierarchical Cross-view fusion (v2: Hand tokens initialized here)
        
        # 4.1 Body Fusion (Global)
        # Inputs: pov_features, third_features, task_tokens [Shape, Body] (from backbone)
        fused_task_tokens_body = self.fusion_neck_body(
            pov_features, third_features, task_tokens
        )
        
        shape_token = fused_task_tokens_body[:, 0:1]
        body_token = fused_task_tokens_body[:, 1:2]
        
        # Prepare learnable hand tokens
        B = pov_img.shape[0]
        l_hand_token_init = self.left_hand_token.expand(B, -1, -1)
        r_hand_token_init = self.right_hand_token.expand(B, -1, -1)
        
        # 4.2 Left Hand Fusion
        # Inputs: LH_Ego, LH_3rd, [L_Hand_Init, Body_Token(detached)]
        lh_task_input = torch.cat([l_hand_token_init, body_token.detach()], dim=1)
        fused_lh_tokens = self.fusion_neck_left_hand(
            left_hand_ego_tokens, left_hand_third_tokens, lh_task_input,
            ego_visibility=left_hand_vis_ego,
            third_visibility=left_hand_vis_3rd
        )
        l_hand_token_final = fused_lh_tokens[:, 0:1]
        
        # 4.3 Right Hand Fusion
        # Inputs: RH_Ego, RH_3rd, [R_Hand_Init, Body_Token(detached)]
        rh_task_input = torch.cat([r_hand_token_init, body_token.detach()], dim=1)
        fused_rh_tokens = self.fusion_neck_right_hand(
            right_hand_ego_tokens, right_hand_third_tokens, rh_task_input,
            ego_visibility=right_hand_vis_ego,
            third_visibility=right_hand_vis_3rd
        )
        r_hand_token_final = fused_rh_tokens[:, 0:1]
        
        # 4.4 Reassemble
        fused_task_tokens = torch.cat([
            shape_token, 
            body_token, 
            l_hand_token_final, 
            r_hand_token_final
        ], dim=1)
        
        # 5. Extract GT
        target_joints_3d_body = None
        target_joints_3d_left_hand = None
        target_joints_3d_right_hand = None
        
        # Try to extract from data_batch first (preferred)
        if data_batch is not None:
            if 'smplx_body_joints' in data_batch:
                target_joints_3d_body = data_batch['smplx_body_joints']
            if 'left_hand_local_joints' in data_batch:
                target_joints_3d_left_hand = data_batch['left_hand_local_joints']
            if 'right_hand_local_joints' in data_batch:
                target_joints_3d_right_hand = data_batch['right_hand_local_joints']
        
        # Fallback to img_metas (legacy)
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
        
        # 6. Compute losses
        losses = self.joint_head.get_loss(
            self.joint_head(fused_task_tokens),
            target,
            target_weight,
            target_joints_3d_body=target_joints_3d_body,
            target_joints_3d_left_hand=target_joints_3d_left_hand,
            target_joints_3d_right_hand=target_joints_3d_right_hand
        )
        
        return losses

    def forward_test(self, pov_img, third_img, 
                     left_hand_ego_img, left_hand_third_img,
                     right_hand_ego_img, right_hand_third_img,
                     img_metas=None, **kwargs):
        
        # Extract visibility from kwargs
        left_hand_vis_ego = kwargs.get('left_hand_vis_ego', None)
        left_hand_vis_3rd = kwargs.get('left_hand_vis_3rd', None)
        right_hand_vis_ego = kwargs.get('right_hand_vis_ego', None)
        right_hand_vis_3rd = kwargs.get('right_hand_vis_3rd', None)
        
        # 1. Extract features
        pov_features = self._extract_tokens(self.pov_backbone, pov_img)
        third_features, task_tokens = self.third_backbone(third_img)
        
        left_hand_ego_tokens = self._extract_tokens(self.left_hand_ego_backbone, left_hand_ego_img)
        left_hand_third_tokens = self._extract_tokens(self.left_hand_third_backbone, left_hand_third_img)
        right_hand_ego_tokens = self._extract_tokens(self.right_hand_ego_backbone, right_hand_ego_img)
        right_hand_third_tokens = self._extract_tokens(self.right_hand_third_backbone, right_hand_third_img)
        
        # 2. Hierarchical Cross-view fusion (v2: Hand tokens initialized here)
        
        # 2.1 Body Fusion (Global)
        # Inputs: pov_features, third_features, task_tokens [Shape, Body]
        fused_task_tokens_body = self.fusion_neck_body(
            pov_features, third_features, task_tokens
        )
        
        # Split tokens
        shape_token = fused_task_tokens_body[:, 0:1]
        body_token = fused_task_tokens_body[:, 1:2]
        
        # Prepare learnable hand tokens
        B = pov_img.shape[0]
        l_hand_token_init = self.left_hand_token.expand(B, -1, -1)
        r_hand_token_init = self.right_hand_token.expand(B, -1, -1)
        
        # 2.2 Left Hand Fusion
        lh_task_input = torch.cat([l_hand_token_init, body_token.detach()], dim=1)
        fused_lh_tokens = self.fusion_neck_left_hand(
            left_hand_ego_tokens, left_hand_third_tokens, lh_task_input,
            ego_visibility=left_hand_vis_ego,
            third_visibility=left_hand_vis_3rd
        )
        l_hand_token_final = fused_lh_tokens[:, 0:1]
        
        # 2.3 Right Hand Fusion
        rh_task_input = torch.cat([r_hand_token_init, body_token.detach()], dim=1)
        fused_rh_tokens = self.fusion_neck_right_hand(
            right_hand_ego_tokens, right_hand_third_tokens, rh_task_input,
            ego_visibility=right_hand_vis_ego,
            third_visibility=right_hand_vis_3rd
        )
        r_hand_token_final = fused_rh_tokens[:, 0:1]
        
        # 2.4 Reassemble
        fused_task_tokens = torch.cat([
            shape_token, 
            body_token, 
            l_hand_token_final, 
            r_hand_token_final
        ], dim=1)
        
        # 3. Predict
        output = self.joint_head(fused_task_tokens)
        
        # 4. Format results for evaluation (match BedlamDualViewDataset expectations)
        results = {}
        B = pov_img.shape[0]
        results['batch_size'] = B
        
        # Map model outputs to dataset expected keys
        if 'body_joints_3d' in output:
            results['keypoints_3d_body'] = output['body_joints_3d'].cpu().numpy()  # (B, 25, 3)
            
        if 'left_hand_joints_3d' in output:
            results['keypoints_3d_left_hand'] = output['left_hand_joints_3d'].cpu().numpy()  # (B, 15, 3)
            
        if 'right_hand_joints_3d' in output:
            results['keypoints_3d_right_hand'] = output['right_hand_joints_3d'].cpu().numpy()  # (B, 15, 3)
            
        if 'shape' in output:
            # Wrap in smplx_params dict for compatibility
            results['smplx_params'] = {
                'shape': output['shape'].cpu().numpy()
            }

        # Add IKNet rotation outputs
        if 'pred_body_rot' in output:
            results['pred_body_rot'] = output['pred_body_rot'].cpu().numpy()
        if 'pred_lhand_rot' in output:
            results['pred_lhand_rot'] = output['pred_lhand_rot'].cpu().numpy()
        if 'pred_rhand_rot' in output:
            results['pred_rhand_rot'] = output['pred_rhand_rot'].cpu().numpy()

        # 5. Extract GT joints if available (for evaluation)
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
