# Copyright (c) OpenMMLab. All rights reserved.
import cv2
import numpy as np
import torch
from ..builder import PIPELINES
from .ego_transform import ResizeImageDual

@PIPELINES.register_module()
class CropHandImages:
    """
    Crop hand images from POV and 3rd view images using bboxes.
    
    Should be placed BEFORE CropThirdViewByBbox if using original 3rd view coordinates.
    
    Required keys: 'pov_img', 'third_img', 'left_hand_bbox', 'right_hand_bbox', 
                   'bbox_ego_left_hand', 'bbox_ego_right_hand'
    Added keys: 'left_hand_ego_img', 'right_hand_ego_img', 
                'left_hand_third_img', 'right_hand_third_img'
    """
    
    def __init__(self, hand_img_size=256):
        self.hand_img_size = hand_img_size
        
    def _crop_hand(self, img, bbox):
        """
        Crop hand from image.
        bbox: [x, y, w, h]
        """
        if bbox is None:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
            
        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        img_h, img_w = img.shape[:2]
        
        # Boundary check
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        
        if w <= 0 or h <= 0:
             return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
             
        crop = img[y:y+h, x:x+w]
        
        if crop.size == 0:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
            
        # Resize to target size immediately? 
        # Or leave it to ResizeImageDualWithHand?
        # The pipeline usually separates cropping and resizing.
        # But here we want fixed size output.
        # Let's resize here to ensure consistency, or let Resize handle it.
        # If we let Resize handle it, we need to store them.
        return crop

    def __call__(self, results: dict) -> dict:
        pov_img = results['pov_img']
        third_img = results['third_img']
        
        # Ego View Hands
        results['left_hand_ego_img'] = self._crop_hand(pov_img, results.get('bbox_ego_left_hand'))
        results['right_hand_ego_img'] = self._crop_hand(pov_img, results.get('bbox_ego_right_hand'))
        
        # 3rd View Hands
        # Note: Assuming third_img is the full image (before CropThirdViewByBbox)
        # If CropThirdViewByBbox ran before, we need to adjust coordinates.
        # But we will configure pipeline to run this first.
        results['left_hand_third_img'] = self._crop_hand(third_img, results.get('left_hand_bbox'))
        results['right_hand_third_img'] = self._crop_hand(third_img, results.get('right_hand_bbox'))
        
        return results

@PIPELINES.register_module()
class ResizeImageDualWithHand(ResizeImageDual):
    """
    Resize POV, 3rd, and Hand images.
    """
    
    def __init__(self, 
                 img_h, 
                 img_w, 
                 img_h_third=None, 
                 img_w_third=None,
                 hand_img_size=256,
                 interpolation=cv2.INTER_LINEAR):
        super().__init__(img_h, img_w, img_h_third, img_w_third, interpolation)
        self.hand_img_size = hand_img_size
        
    def __call__(self, results: dict) -> dict:
        # Resize Body Images (using parent logic)
        results = super().__call__(results)
        
        # Resize Hand Images
        for key in ['left_hand_ego_img', 'right_hand_ego_img', 'left_hand_third_img', 'right_hand_third_img']:
            img = results[key]
            if img.shape[0] != self.hand_img_size or img.shape[1] != self.hand_img_size:
                img = cv2.resize(img, (self.hand_img_size, self.hand_img_size), interpolation=self.interpolation)
            results[key] = img
            
        return results

@PIPELINES.register_module()
class ToTensorDualWithHand:
    """Convert all images to tensors."""
    
    def __init__(self, device='cpu'):
        self.device = device
    
    def _to_tensor(self, x):
        return torch.from_numpy(x.astype('float32')).permute(2, 0, 1).to(
            self.device).div_(255.0)
    
    def __call__(self, results: dict) -> dict:
        for key in ['pov_img', 'third_img', 'left_hand_ego_img', 'right_hand_ego_img', 
                    'left_hand_third_img', 'right_hand_third_img']:
            results[key] = self._to_tensor(results[key])
        return results

@PIPELINES.register_module()
class NormalizeTensorDualWithHand:
    """Normalize all images."""
    
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
    
    def __call__(self, results: dict) -> dict:
        from torchvision.transforms import functional as F
        for key in ['pov_img', 'third_img', 'left_hand_ego_img', 'right_hand_ego_img', 
                    'left_hand_third_img', 'right_hand_third_img']:
            results[key] = F.normalize(results[key], mean=self.mean, std=self.std, inplace=True)
        return results

@PIPELINES.register_module()
class CollectDualWithHand:
    """Collect keys including hand images."""
    
    def __init__(self, keys, meta_keys=()):
        self.keys = keys
        self.meta_keys = meta_keys
    
    def __call__(self, results: dict) -> dict:
        from mmcv.parallel import DataContainer as DC
        
        data = {}
        img_metas = {}
        
        for key in self.keys:
            if key in results:
                if key == 'smplx_params' and isinstance(results[key], dict):
                    for param_name, param_value in results[key].items():
                        if isinstance(param_value, torch.Tensor):
                            data[f'smplx_{param_name}'] = param_value
                        elif isinstance(param_value, np.ndarray):
                            data[f'smplx_{param_name}'] = torch.from_numpy(param_value).float()
                        else:
                            data[f'smplx_{param_name}'] = torch.tensor(param_value).float()
                else:
                    data[key] = results[key]
        
        for key in self.meta_keys:
            if key in results:
                img_metas[key] = results[key]
        
        if img_metas:
            data['img_metas'] = DC(img_metas, cpu_only=True)
            
        return data

@PIPELINES.register_module()
class RandomMaskHandImage:
    """
    Randomly mask hand images to simulate occlusion or missing data.
    Only applies to hand images (left/right, ego/third).
    
    Args:
        prob (float): Probability of masking happening for a hand side.
        mask_type (str): 'gray' or 'noise'.
    """
    def __init__(self, prob=0.5, mask_type='gray'):
        self.prob = prob
        self.mask_type = mask_type
        
    def _mask_img(self, img):
        h, w, c = img.shape
        if self.mask_type == 'gray':
            return np.full((h, w, c), 128, dtype=np.uint8)
        elif self.mask_type == 'noise':
            return np.random.randint(0, 256, (h, w, c), dtype=np.uint8)
        return img

    def __call__(self, results: dict) -> dict:
        # Left Hand
        if np.random.rand() < self.prob:
            # Choose one view to mask
            if np.random.rand() < 0.5:
                results['left_hand_ego_img'] = self._mask_img(results['left_hand_ego_img'])
            else:
                results['left_hand_third_img'] = self._mask_img(results['left_hand_third_img'])
                
        # Right Hand
        if np.random.rand() < self.prob:
            if np.random.rand() < 0.5:
                results['right_hand_ego_img'] = self._mask_img(results['right_hand_ego_img'])
            else:
                results['right_hand_third_img'] = self._mask_img(results['right_hand_third_img'])
                
        return results
