# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os
import numpy as np
from ...builder import DATASETS
from .bedlam_dual_view_dataset import BedlamDualViewDataset

@DATASETS.register_module()
class BedlamDualViewHandDataset(BedlamDualViewDataset):
    """
    BEDLAM Dual-View Hand Dataset
    
    Inherits from BedlamDualViewDataset.
    Adds support for hand bounding boxes and hand crops.
    """
    
    def prepare_data(self, idx):
        """
        Prepare data for a single frame with dual-view and hand bboxes.
        """
        # Get base data from parent class
        result = super().prepare_data(idx)
        
        data = self.data_info[idx]
        
        # Add Hand BBoxes
        # 3rd View Hand BBoxes
        if 'left_hand_bbox' in data:
            result['left_hand_bbox'] = data['left_hand_bbox']
        else:
            result['left_hand_bbox'] = None
            
        if 'right_hand_bbox' in data:
            result['right_hand_bbox'] = data['right_hand_bbox']
        else:
            result['right_hand_bbox'] = None
            
        # Ego View Hand BBoxes
        if 'bbox_ego_left_hand' in data:
            result['bbox_ego_left_hand'] = data['bbox_ego_left_hand']
        else:
            result['bbox_ego_left_hand'] = None
            
        if 'bbox_ego_right_hand' in data:
            result['bbox_ego_right_hand'] = data['bbox_ego_right_hand']
        else:
            result['bbox_ego_right_hand'] = None
            
        return result
