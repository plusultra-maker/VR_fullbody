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
class CropHandImagesEquidistant:
    """
    Crop hand images with Equidistant projection support for Ego View.
    
    For Ego View:
        Uses Equidistant bbox (theta_center, phi_center, delta_theta) to crop
        a spherical region and remap to a square image.
        
        朝向规则:
        - Up方向 = 沿半径向外 (远离图像中心，对应theta增大)
        - Left/Right方向 = 垂直于半径方向
        
    For 3rd View:
        Uses standard XYWH bbox crop (same as CropHandImages).
    
    Required keys: 'pov_img', 'third_img', 'left_hand_bbox', 'right_hand_bbox',
                   'bbox_ego_left_hand_equid', 'bbox_ego_right_hand_equid'
    Added keys: 'left_hand_ego_img', 'right_hand_ego_img', 
                'left_hand_third_img', 'right_hand_third_img'
    """
    
    def __init__(self, 
                 hand_img_size=256,
                 equidistant_cfg=None,
                 use_equidistant_for_ego=True):
        """
        Args:
            hand_img_size (int): Output hand image size (square).
            equidistant_cfg (dict): Equidistant camera config with keys:
                - focal_length: f for r = f * theta
                - img_w, img_h: Original ego image size
                - cx, cy: Image center
            use_equidistant_for_ego (bool): If True, use equidistant crop for ego.
                                            If False, fall back to pixel bbox.
        """
        self.hand_img_size = hand_img_size
        self.use_equidistant_for_ego = use_equidistant_for_ego
        
        # Default equidistant config
        self.equid_cfg = equidistant_cfg or {
            'focal_length': 326.0,
            'img_w': 1024,
            'img_h': 1024,
            'cx': 512.0,
            'cy': 512.0,
        }
        
    def _crop_hand_standard(self, img, bbox):
        """Standard XYWH bbox crop."""
        if bbox is None:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
            
        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        img_h, img_w = img.shape[:2]
        
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        
        if w <= 0 or h <= 0:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
             
        crop = img[y:y+h, x:x+w]
        
        if crop.size == 0:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
            
        return crop
        
    def _crop_hand_equidistant(self, img, equid_bbox, pixel_bbox_fallback=None):
        """
        Equidistant projection crop (修正版：与预处理脚本一致)
        
        基于平行于半径的直线 + 同心圆定义的bbox进行crop。
        
        ⭐⭐⭐ 几何逻辑（与preprocess脚本一致）：
        - bbox定义：两条平行于半径的直线 + 两个同心圆
        - 使用像素空间的delta_pixel_radial和delta_pixel_perp
        - 朝向：上 = 沿半径向外（远离图像中心）
        
        Args:
            img: (H, W, 3) input ego image
            equid_bbox: numpy array [theta_c, phi_c, delta_theta, delta_pixel_radial, 
                                     delta_pixel_perp, r_center, cos_theta]
            pixel_bbox_fallback: [x, y, w, h] fallback if equidistant fails
        """
        if equid_bbox is None or len(equid_bbox) < 3:
            if pixel_bbox_fallback is not None:
                return self._crop_hand_standard(img, pixel_bbox_fallback)
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
        
        # 提取参数
        theta_c = equid_bbox[0]
        phi_c = equid_bbox[1]  # 这是半径方向的角度
        delta_theta = equid_bbox[2]
        
        # ⭐ 关键：使用像素空间的尺寸，而非角度
        f = self.equid_cfg['focal_length']
        
        # 获取像素尺寸（如果有的话）
        if len(equid_bbox) >= 6:
            delta_pixel_radial = equid_bbox[3]  # 径向尺寸（像素）
            delta_pixel_perp = equid_bbox[4]    # 横向尺寸（像素）
            r_center = equid_bbox[5]            # 中心到图像中心的距离（像素）
        else:
            # Fallback: 从角度计算
            delta_pixel_radial = delta_theta * f
            delta_pixel_perp = delta_theta * f
            r_center = theta_c * f
        
        # Validate
        if delta_pixel_radial <= 0 or delta_pixel_perp <= 0 or r_center <= 0:
            if pixel_bbox_fallback is not None:
                return self._crop_hand_standard(img, pixel_bbox_fallback)
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
        
        cx = self.equid_cfg['cx']
        cy = self.equid_cfg['cy']
        output_size = self.hand_img_size
        
        # ⭐ 半径方向和垂直方向的单位向量
        rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
        perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])
        
        # 创建输出图像的采样网格
        # u_out: x轴（列），从-1到1，对应垂直于半径方向
        # v_out: y轴（行），从-1到1，对应沿半径方向
        # 朝向规则：输出图像的上方对应远离中心方向
        u_out = np.linspace(-1, 1, output_size)
        v_out = np.linspace(-1, 1, output_size)
        uu, vv = np.meshgrid(u_out, v_out)
        
        # ⭐ 映射到原图坐标（与预处理脚本一致）
        # 沿半径方向的偏移：-vv * delta_pixel_radial（负号使得输出图像上方对应远离中心）
        # 垂直方向的偏移：uu * delta_pixel_perp
        r_sample = r_center - vv * delta_pixel_radial  # 注意负号
        perp_sample = uu * delta_pixel_perp
        
        # 计算原图像素坐标
        x_sample = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
        y_sample = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]
        
        # 使用cv2.remap进行双线性插值
        map_x = x_sample.astype(np.float32)
        map_y = y_sample.astype(np.float32)
        
        cropped = cv2.remap(img, map_x, map_y, 
                            interpolation=cv2.INTER_LINEAR, 
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))
        
        return cropped

    def __call__(self, results: dict) -> dict:
        pov_img = results['pov_img']
        third_img = results['third_img']
        
        # === Ego View Hands ===
        if self.use_equidistant_for_ego:
            # Left hand
            lh_equid = results.get('bbox_ego_left_hand_equid')
            lh_valid = results.get('bbox_ego_left_hand_equid_valid', False)
            lh_pixel = results.get('bbox_ego_left_hand_pixel')
            if lh_pixel is None:
                lh_pixel = results.get('bbox_ego_left_hand')
            
            if lh_valid and lh_equid is not None:
                results['left_hand_ego_img'] = self._crop_hand_equidistant(pov_img, lh_equid, lh_pixel)
            else:
                results['left_hand_ego_img'] = self._crop_hand_standard(pov_img, lh_pixel)
            
            # Right hand
            rh_equid = results.get('bbox_ego_right_hand_equid')
            rh_valid = results.get('bbox_ego_right_hand_equid_valid', False)
            rh_pixel = results.get('bbox_ego_right_hand_pixel')
            if rh_pixel is None:
                rh_pixel = results.get('bbox_ego_right_hand')
            
            if rh_valid and rh_equid is not None:
                results['right_hand_ego_img'] = self._crop_hand_equidistant(pov_img, rh_equid, rh_pixel)
            else:
                results['right_hand_ego_img'] = self._crop_hand_standard(pov_img, rh_pixel)
        else:
            # Fallback to standard pixel bbox crop
            results['left_hand_ego_img'] = self._crop_hand_standard(
                pov_img, results.get('bbox_ego_left_hand'))
            results['right_hand_ego_img'] = self._crop_hand_standard(
                pov_img, results.get('bbox_ego_right_hand'))
        
        # === 3rd View Hands (always standard crop) ===
        results['left_hand_third_img'] = self._crop_hand_standard(
            third_img, results.get('left_hand_bbox'))
        results['right_hand_third_img'] = self._crop_hand_standard(
            third_img, results.get('right_hand_bbox'))
        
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
class CollectDualWithHandEquidistant:
    """
    Collect keys including hand images with Equidistant bbox support.
    
    Extended from CollectDualWithHand to handle:
    - Gender (one-hot encoding)
    - Normalized bbox (4D arrays)
    - Equidistant bbox (7D arrays)
    - Ego camera pose (dict)
    """
    
    def __init__(self, keys, meta_keys=()):
        self.keys = keys
        self.meta_keys = meta_keys
    
    def __call__(self, results: dict) -> dict:
        from mmcv.parallel import DataContainer as DC
        
        data = {}
        img_metas = {}
        
        for key in self.keys:
            if key not in results:
                continue
                
            value = results[key]
            
            # Handle different types
            if key == 'smplx_params' and isinstance(value, dict):
                # Flatten SMPLX params dict
                for param_name, param_value in value.items():
                    if isinstance(param_value, torch.Tensor):
                        data[f'smplx_{param_name}'] = param_value
                    elif isinstance(param_value, np.ndarray):
                        data[f'smplx_{param_name}'] = torch.from_numpy(param_value).float()
                    else:
                        data[f'smplx_{param_name}'] = torch.tensor(param_value).float()
                        
            elif isinstance(value, np.ndarray):
                # Convert numpy to tensor
                data[key] = torch.from_numpy(value).float()
                
            elif isinstance(value, torch.Tensor):
                data[key] = value
                
            elif isinstance(value, (int, float)):
                data[key] = torch.tensor([value]).float()
                
            elif isinstance(value, dict):
                # Handle dicts like bbox_3rd_norm, ego_camera_pose
                # For model input, flatten to tensor if possible
                if all(isinstance(v, (int, float, np.floating)) for v in value.values()):
                    # Flatten dict to array
                    arr = np.array(list(value.values()), dtype=np.float32)
                    data[key] = torch.from_numpy(arr)
                else:
                    # Keep as dict (will be in meta)
                    img_metas[key] = value
            else:
                # Keep as is (will be in data)
                data[key] = value
        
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
