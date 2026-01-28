# Copyright (c) OpenMMLab. All rights reserved.
"""
BEDLAM Dual-View Hand Dataset with Equidistant Support

支持新的Equidistant预处理数据格式:
- gender: 'male' / 'female'
- bbox_3rd_norm: 归一化的3rd view human bbox
- left/right_hand_bbox_3rd_norm: 归一化的3rd view hand bbox  
- bbox_ego_left/right_hand_equid: Equidistant球面坐标的ego view hand bbox
- ego_camera_pose: Ego相机位姿
"""
import copy
import os
import numpy as np
from ...builder import DATASETS
from .bedlam_dual_view_hand_dataset import BedlamDualViewHandDataset


@DATASETS.register_module()
class BedlamDualViewHandEquidistantDataset(BedlamDualViewHandDataset):
    """
    BEDLAM Dual-View Hand Dataset with Equidistant Support
    
    Inherits from BedlamDualViewHandDataset.
    Adds support for:
    - Gender field
    - Normalized bbox fields
    - Equidistant hand bbox
    - Ego camera pose
    - Visibility-based filtering
    """
    
    def __init__(self, 
                 ann_file,
                 pov_img_prefix,
                 third_img_prefix,
                 data_cfg,
                 pipeline,
                 dset='bedlam_dual',
                 test_mode=False,
                 force_full_test=False,
                 visibility_threshold=None):
        """
        Args:
            visibility_threshold (float, optional): If set, filter out samples 
                where BOTH hands have visibility < threshold.
        """
        self.visibility_threshold = visibility_threshold
        
        super().__init__(
            ann_file=ann_file,
            pov_img_prefix=pov_img_prefix,
            third_img_prefix=third_img_prefix,
            data_cfg=data_cfg,
            pipeline=pipeline,
            dset=dset,
            test_mode=test_mode,
            force_full_test=force_full_test
        )
        
    def load_annotations(self):
        """Load annotations without filtering.
        
        Note: visibility_threshold is NOT used to filter samples.
        Instead, it's passed to the model for attention masking and loss weighting.
        All samples are kept regardless of visibility - the model handles occlusion.
        """
        data_list = super().load_annotations()
        
        # Log visibility statistics for debugging (without filtering)
        if self.visibility_threshold is not None and not self.test_mode:
            low_vis_count = 0
            for item in data_list:
                lh_vis_3rd = item.get('left_hand_visibility_3rd', 1.0)
                rh_vis_3rd = item.get('right_hand_visibility_3rd', 1.0)
                lh_vis_ego = item.get('left_hand_visibility_ego', 1.0)
                rh_vis_ego = item.get('right_hand_visibility_ego', 1.0)
                
                max_lh_vis = max(lh_vis_3rd, lh_vis_ego)
                max_rh_vis = max(rh_vis_3rd, rh_vis_ego)
                
                if max_lh_vis < self.visibility_threshold and max_rh_vis < self.visibility_threshold:
                    low_vis_count += 1
            
            print(f"   📊 Visibility stats: {low_vis_count}/{len(data_list)} samples have both hands "
                  f"visibility < {self.visibility_threshold} (samples NOT filtered, used for attention masking)")
            
        return data_list
    
    def prepare_data(self, idx):
        """
        Prepare data for a single frame with Equidistant support.
        """
        # Get base data from parent class
        result = super().prepare_data(idx)
        
        data = self.data_info[idx]
        
        # ===== Gender =====
        if 'gender' in data:
            # Convert to numeric: 'male' -> 0, 'female' -> 1
            gender_str = data['gender']
            if gender_str == 'male':
                result['gender'] = np.array([1, 0], dtype=np.float32)  # One-hot: [male, female]
            else:
                result['gender'] = np.array([0, 1], dtype=np.float32)
            result['gender_str'] = gender_str
        else:
            result['gender'] = np.array([0.5, 0.5], dtype=np.float32)  # Unknown
            result['gender_str'] = 'neutral'
            
        # ===== Normalized BBox (3rd View Human) =====
        if 'bbox_3rd_norm' in data and data['bbox_3rd_norm'] is not None:
            bbox_norm = data['bbox_3rd_norm']
            result['bbox_3rd_norm'] = np.array([
                bbox_norm['center_x'],
                bbox_norm['center_y'],
                bbox_norm['width'],
                bbox_norm['height']
            ], dtype=np.float32)
        else:
            result['bbox_3rd_norm'] = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
            
        # ===== Normalized Hand BBox (3rd View) =====
        # Left Hand
        if 'left_hand_bbox_3rd_norm' in data and data['left_hand_bbox_3rd_norm'] is not None:
            bbox_norm = data['left_hand_bbox_3rd_norm']
            result['left_hand_bbox_3rd_norm'] = np.array([
                bbox_norm['center_x'],
                bbox_norm['center_y'],
                bbox_norm['width'],
                bbox_norm['height']
            ], dtype=np.float32)
        else:
            result['left_hand_bbox_3rd_norm'] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            
        # Right Hand
        if 'right_hand_bbox_3rd_norm' in data and data['right_hand_bbox_3rd_norm'] is not None:
            bbox_norm = data['right_hand_bbox_3rd_norm']
            result['right_hand_bbox_3rd_norm'] = np.array([
                bbox_norm['center_x'],
                bbox_norm['center_y'],
                bbox_norm['width'],
                bbox_norm['height']
            ], dtype=np.float32)
        else:
            result['right_hand_bbox_3rd_norm'] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            
        # ===== Equidistant Hand BBox (Ego View) =====
        # Left Hand
        if 'bbox_ego_left_hand_equid' in data and data['bbox_ego_left_hand_equid'] is not None:
            equid = data['bbox_ego_left_hand_equid']
            if equid.get('valid', False):
                result['bbox_ego_left_hand_equid'] = np.array([
                    equid['theta_center'],
                    equid['phi_center'],
                    equid['delta_theta'],
                    equid.get('delta_pixel_radial', equid['delta_theta'] * 326.0),
                    equid.get('delta_pixel_perp', equid['delta_theta'] * 326.0),
                    equid.get('r_center', 0.0),
                    equid.get('cos_theta', 1.0),
                ], dtype=np.float32)
                result['bbox_ego_left_hand_equid_valid'] = True
                # Also keep pixel bbox as fallback
                if 'pixel_bbox' in equid:
                    result['bbox_ego_left_hand_pixel'] = np.array(equid['pixel_bbox'], dtype=np.float32)
            else:
                result['bbox_ego_left_hand_equid'] = np.zeros(7, dtype=np.float32)
                result['bbox_ego_left_hand_equid_valid'] = False
        else:
            result['bbox_ego_left_hand_equid'] = np.zeros(7, dtype=np.float32)
            result['bbox_ego_left_hand_equid_valid'] = False
            
        # Right Hand
        if 'bbox_ego_right_hand_equid' in data and data['bbox_ego_right_hand_equid'] is not None:
            equid = data['bbox_ego_right_hand_equid']
            if equid.get('valid', False):
                result['bbox_ego_right_hand_equid'] = np.array([
                    equid['theta_center'],
                    equid['phi_center'],
                    equid['delta_theta'],
                    equid.get('delta_pixel_radial', equid['delta_theta'] * 326.0),
                    equid.get('delta_pixel_perp', equid['delta_theta'] * 326.0),
                    equid.get('r_center', 0.0),
                    equid.get('cos_theta', 1.0),
                ], dtype=np.float32)
                result['bbox_ego_right_hand_equid_valid'] = True
                if 'pixel_bbox' in equid:
                    result['bbox_ego_right_hand_pixel'] = np.array(equid['pixel_bbox'], dtype=np.float32)
            else:
                result['bbox_ego_right_hand_equid'] = np.zeros(7, dtype=np.float32)
                result['bbox_ego_right_hand_equid_valid'] = False
        else:
            result['bbox_ego_right_hand_equid'] = np.zeros(7, dtype=np.float32)
            result['bbox_ego_right_hand_equid_valid'] = False
            
        # ===== Ego Camera Pose =====
        if 'ego_camera_pose' in data and data['ego_camera_pose'] is not None:
            pose = data['ego_camera_pose']
            result['ego_camera_pose'] = {
                'position': np.array(pose['position'], dtype=np.float32),
                'rotation_w2c': np.array(pose['rotation_w2c'], dtype=np.float32),
                'rotation_rotvec': np.array(pose['rotation_rotvec'], dtype=np.float32),
                'translation_w2c': np.array(pose['translation_w2c'], dtype=np.float32),
            }
        else:
            result['ego_camera_pose'] = None
            
        # ===== 3rd View Hand BBox (for compatibility with old pipeline) =====
        # Map new field names to old field names expected by CropHandImages
        if 'left_hand_bbox_3rd' in data:
            result['left_hand_bbox'] = data['left_hand_bbox_3rd']
        if 'right_hand_bbox_3rd' in data:
            result['right_hand_bbox'] = data['right_hand_bbox_3rd']
            
        return result
