import cv2
import numpy as np
from copy import copy, deepcopy
from mmpose.datasets.builder import PIPELINES
from mmpose.utils.visualization.skeleton import Skeleton
import math
import torch
from torchvision.transforms import functional as F


@PIPELINES.register_module()
class CopyImage:
    def __init__(self, source='img', target='img_copy'):
        super().__init__()
        self.source = source
        self.target = target

    def __call__(self, results: dict) -> dict:
        results[self.target] = deepcopy(results[self.source])
        return results

@PIPELINES.register_module()
class ToTensorWithName:

    def __init__(self, device='cpu', img_name='img'):
        self.device = device
        self.img_name = img_name

    def _to_tensor(self, x):
        return torch.from_numpy(x.astype('float32')).permute(2, 0, 1).to(
            self.device).div_(255.0)

    def __call__(self, results):
        results[self.img_name] = self._to_tensor(results[self.img_name])

        return results


@PIPELINES.register_module()
class NormalizeTensorWithName:

    def __init__(self, mean, std, img_name='img'):
        self.mean = mean
        self.std = std

        self.img_name = img_name

    def __call__(self, results):
        if isinstance(results[self.img_name], (list, tuple)):
            results[self.img_name] = [
                F.normalize(img, mean=self.mean, std=self.std, inplace=True)
                for img in results[self.img_name]
            ]
        else:
            results[self.img_name] = F.normalize(
                results[self.img_name], mean=self.mean, std=self.std, inplace=True)

        return results


@PIPELINES.register_module()
class Generate2DPose:
    def __init__(self, fisheye_model_path):
        super().__init__()
        self.skeleton_model = Skeleton(fisheye_model_path)

    def __call__(self, results: dict) -> dict:
        pose_3d = results['keypoints_3d']
        results['keypoints_2d_visible'] = results['keypoints_3d_visible']
        # solved: some joints are: (0, 0, 0)
        pose_2d = np.zeros((pose_3d.shape[0], 2))
        pose_3d_vis = pose_3d[results['keypoints_3d_visible'] > 0]
        pose_2d_vis = self.skeleton_model.camera.world2camera(pose_3d_vis)
        pose_2d[results['keypoints_2d_visible'] > 0] = pose_2d_vis

        results['keypoints_2d'] = pose_2d

        return results


@PIPELINES.register_module()
class Generate2DPoseConfidence:
    def __init__(self):
        super().__init__()

    def __call__(self, results: dict) -> dict:
        joints_2d = results['keypoints_2d']
        results['joints_2d'] = joints_2d
        joints_3d = np.zeros((joints_2d.shape[0], 3))
        joints_3d[:, :2] = joints_2d
        joints_3d[:, 2] = deepcopy(results['keypoints_2d_visible'])
        results['joints_3d'] = joints_3d
        results['joints_3d_visible'] = np.expand_dims(results['keypoints_2d_visible'], axis=1)
        return results


@PIPELINES.register_module()
class CropImage:
    def __init__(self, crop_left, crop_right, crop_top, crop_bottom):
        super().__init__()
        self.crop_left = crop_left
        self.crop_right = crop_right
        self.crop_top = crop_top
        self.crop_bottom = crop_bottom

    def __call__(self, results: dict) -> dict:
        img = results['img']
        img_h, img_w, c = img.shape
        img = img[self.crop_top: img_h-self.crop_bottom, self.crop_left: img_w-self.crop_right, :]
        results['img'] = img

        # the 2d joints should also be treated here
        if 'keypoints_2d' in results:
            joint_2d = results['keypoints_2d']
            joint_2d[:, 0] -= self.crop_left
            joint_2d[:, 1] -= self.crop_top
            results['keypoints_2d'] = joint_2d
        return results


@PIPELINES.register_module()
class ResizeImage:
    def __init__(self, img_h, img_w, interpolation=cv2.INTER_LINEAR):
        super().__init__()
        self.target_img_h = img_h
        self.target_img_w = img_w
        self.interpolation = interpolation

    def __call__(self, results: dict) -> dict:
        img = results['img']
        img_h, img_w, c = img.shape
        img = cv2.resize(img, dsize=(self.target_img_w, self.target_img_h), interpolation=cv2.INTER_LINEAR)
        results['img'] = img

        scale_w = self.target_img_w / img_w
        scale_h = self.target_img_h / img_h

        if 'keypoints_2d' in results:
            joints_2d = results['keypoints_2d']
            joints_2d[:, 0] *= scale_w
            joints_2d[:, 1] *= scale_h
            results['keypoints_2d'] = joints_2d
        return results


@PIPELINES.register_module()
class CropCircle:
    def __init__(self, img_h, img_w, center=None, radius=None):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.mask = self.make_circle_mask(img_h, img_w, center, radius)

    def make_circle_mask(self, img_h=1024, img_w=1280, center=None, radius=None):
        circle_mask = np.zeros(shape=(img_h, img_w, 3), dtype=np.uint8)
        if center is None:
            center = (img_w // 2, img_h // 2)
        if radius is None:
            radius = int(360 / 1024 * img_h * np.sqrt(2))
        circle_mask = cv2.circle(circle_mask, center=center, radius=radius,
                                 color=(255, 255, 255), thickness=-1)
        circle_mask = (circle_mask > 0).astype(np.uint8)
        return circle_mask

    def __call__(self, results: dict) -> dict:
        img = results['img']

        # resize if the image size is different
        img_h, img_w, c = img.shape
        if img_h != self.img_h or img_w != self.img_w:
            scale_h = img_h / self.img_h
            scale_w = img_w / self.img_w
            if math.isclose(scale_w, scale_h, rel_tol=1e-5):
                img = cv2.resize(img, dsize=(self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
            else:
                raise Exception('The ratio of height and width of input image does not match')

        results['img'] = self.mask * img
        return results


# ============================================================================
# Dual-View Pipeline Transforms
# ============================================================================

@PIPELINES.register_module()
class LoadDualImageFromFile:
    """Load both POV and 3rd person images from file.
    
    Required keys: 'pov_image_file', 'third_image_file'
    Added keys: 'pov_img', 'third_img'
    """
    
    def __init__(self, to_float32=False, color_type='color', channel_order='rgb'):
        import mmcv
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client = mmcv.FileClient(backend='disk')
    
    def __call__(self, results: dict) -> dict:
        import mmcv
        
        # Load POV image
        pov_path = results['pov_image_file']
        pov_bytes = self.file_client.get(pov_path)
        try:
            pov_img = mmcv.imfrombytes(
                pov_bytes, flag=self.color_type, channel_order=self.channel_order)
        except Exception as e:
            raise ValueError(f'Error decoding POV image {pov_path}: {e}')

        if pov_img is None:
            raise ValueError(f'Failed to read POV image: {pov_path}')
        if self.to_float32:
            pov_img = pov_img.astype(np.float32)
        
        # Load 3rd person image
        third_path = results['third_image_file']
        third_bytes = self.file_client.get(third_path)
        try:
            third_img = mmcv.imfrombytes(
                third_bytes, flag=self.color_type, channel_order=self.channel_order)
        except Exception as e:
            raise ValueError(f'Error decoding 3rd image {third_path}: {e}')

        if third_img is None:
            raise ValueError(f'Failed to read 3rd image: {third_path}')
        if self.to_float32:
            third_img = third_img.astype(np.float32)
        
        results['pov_img'] = pov_img
        results['third_img'] = third_img
        
        return results


@PIPELINES.register_module()
class Generate2DPoseDual:
    """Generate 2D pose projections for both POV and 3rd views."""
    
    def __init__(self, fisheye_model_path):
        super().__init__()
        self.skeleton_model = Skeleton(fisheye_model_path)
    
    def __call__(self, results: dict) -> dict:
        pose_3d = results['keypoints_3d']
        results['keypoints_2d_visible'] = results['keypoints_3d_visible']
        
        # Project 3D to 2D
        pose_2d = np.zeros((pose_3d.shape[0], 2))
        pose_3d_vis = pose_3d[results['keypoints_3d_visible'] > 0]
        pose_2d_vis = self.skeleton_model.camera.world2camera(pose_3d_vis)
        pose_2d[results['keypoints_2d_visible'] > 0] = pose_2d_vis
        
        results['keypoints_2d'] = pose_2d
        
        return results


@PIPELINES.register_module()
class CropCircleDual:
    """Crop fisheye circle ROI for both POV and 3rd images."""
    
    def __init__(self, img_h, img_w, center=None, radius=None):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.mask = self.make_circle_mask(img_h, img_w, center, radius)
    
    def make_circle_mask(self, img_h=1024, img_w=1280, center=None, radius=None):
        circle_mask = np.zeros(shape=(img_h, img_w, 3), dtype=np.uint8)
        if center is None:
            center = (img_w // 2, img_h // 2)
        if radius is None:
            radius = int(360 / 1024 * img_h * np.sqrt(2))
        circle_mask = cv2.circle(circle_mask, center=center, radius=radius,
                                 color=(255, 255, 255), thickness=-1)
        circle_mask = (circle_mask > 0).astype(np.uint8)
        return circle_mask
    
    def _crop_single_image(self, img):
        """Crop a single image."""
        img_h, img_w, c = img.shape
        if img_h != self.img_h or img_w != self.img_w:
            scale_h = img_h / self.img_h
            scale_w = img_w / self.img_w
            if math.isclose(scale_w, scale_h, rel_tol=1e-5):
                img = cv2.resize(img, dsize=(self.img_w, self.img_h), 
                                 interpolation=cv2.INTER_LINEAR)
            else:
                raise Exception('The ratio of height and width does not match')
        return self.mask * img
    
    def __call__(self, results: dict) -> dict:
        results['pov_img'] = self._crop_single_image(results['pov_img'])
        results['third_img'] = self._crop_single_image(results['third_img'])
        return results


@PIPELINES.register_module()
class CropThirdViewByBbox:
    """
    Crop 3rd view image using precomputed bbox.
    
    根据预处理阶段计算的bbox裁剪3rd view图像。
    bbox格式为[x, y, w, h] (XYWH格式)，已经过SMPLer-X风格处理（aspect ratio=0.75）
    
    Required keys: 'third_img', 'bbox_3rd'
    Modified keys: 'third_img'
    Added keys: 'bbox_3rd_original' (保存原始bbox用于调试)
    """
    
    def __init__(self, use_bbox=True):
        """
        Args:
            use_bbox (bool): 是否使用bbox裁剪。如果False，使用整张图像
        """
        super().__init__()
        self.use_bbox = use_bbox
    
    def __call__(self, results: dict) -> dict:
        third_img = results['third_img']
        
        if not self.use_bbox or 'bbox_3rd' not in results or results['bbox_3rd'] is None:
            # 如果没有bbox或选择不使用，保持原图
            results['bbox_3rd_original'] = None
            return results
        
        bbox = results['bbox_3rd']  # [x, y, w, h]
        
        # 保存原始bbox用于调试
        results['bbox_3rd_original'] = bbox.copy() if isinstance(bbox, np.ndarray) else list(bbox)
        
        # 提取bbox坐标
        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        
        # 边界检查
        img_h, img_w = third_img.shape[:2]
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        
        # 裁剪
        third_img_cropped = third_img[y:y+h, x:x+w]
        
        # 检查裁剪是否有效
        if third_img_cropped.size == 0:
            print(f"警告: bbox裁剪失败，使用原图。bbox=[{x},{y},{w},{h}], img_shape={third_img.shape}")
            return results
        
        results['third_img'] = third_img_cropped
        
        return results


@PIPELINES.register_module()
class ResizeImageDual:
    """
    Resize both POV and 3rd images to different target sizes.
    
    POV: 原始1024x1024 → 256x256 (正方形，直接resize)
    3rd: bbox裁剪后(已经是3:4比例) → 192x256 (竖版，宽高比3:4)
    
    注意：
    - POV使用img_h=img_w（正方形）
    - 3rd使用img_h_third和img_w_third（竖版，通常192x256）
    """
    
    def __init__(self, 
                 img_h, 
                 img_w, 
                 img_h_third=None, 
                 img_w_third=None,
                 interpolation=cv2.INTER_LINEAR):
        """
        Args:
            img_h (int): POV图像目标高度
            img_w (int): POV图像目标宽度
            img_h_third (int, optional): 3rd图像目标高度。如果None，使用img_h
            img_w_third (int, optional): 3rd图像目标宽度。如果None，使用img_w
            interpolation: OpenCV插值方法
        """
        super().__init__()
        self.pov_target_h = img_h
        self.pov_target_w = img_w
        self.third_target_h = img_h_third if img_h_third is not None else img_h
        self.third_target_w = img_w_third if img_w_third is not None else img_w
        self.interpolation = interpolation
    
    def __call__(self, results: dict) -> dict:
        # Resize POV image (256x256正方形)
        pov_img = results['pov_img']
        pov_img = cv2.resize(pov_img, 
                             dsize=(self.pov_target_w, self.pov_target_h),
                             interpolation=self.interpolation)
        results['pov_img'] = pov_img
        
        # Resize 3rd image (192x256竖版)
        third_img = results['third_img']
        third_img = cv2.resize(third_img, 
                               dsize=(self.third_target_w, self.third_target_h),
                               interpolation=self.interpolation)
        results['third_img'] = third_img
        
        return results


@PIPELINES.register_module()
class ResizeImageDual_Old:
    """旧版本的ResizeImageDual，保留用于兼容性"""
    
    def __init__(self, img_h, img_w, interpolation=cv2.INTER_LINEAR):
        super().__init__()
        self.target_img_h = img_h
        self.target_img_w = img_w
        self.interpolation = interpolation
    
    def __call__(self, results: dict) -> dict:
        # Resize POV image
        pov_img = results['pov_img']
        pov_img = cv2.resize(pov_img, dsize=(self.target_img_w, self.target_img_h),
                             interpolation=self.interpolation)
        results['pov_img'] = pov_img
        
        # Resize 3rd image
        third_img = results['third_img']
        third_img = cv2.resize(third_img, dsize=(self.target_img_w, self.target_img_h),
                               interpolation=self.interpolation)
        results['third_img'] = third_img
        
        # Update 2D keypoints if present
        if 'keypoints_2d' in results:
            # Note: This assumes the original image size is stored somewhere
            # For simplicity, we'll skip the scaling here since we're predicting SMPLX params
            pass
        
        return results


@PIPELINES.register_module()
class Generate2DPoseConfidenceDual:
    """Generate 2D pose confidence for dual views."""
    
    def __init__(self):
        super().__init__()
    
    def __call__(self, results: dict) -> dict:
        if 'keypoints_2d' in results:
            joints_2d = results['keypoints_2d']
            results['joints_2d'] = joints_2d
            joints_3d = np.zeros((joints_2d.shape[0], 3))
            joints_3d[:, :2] = joints_2d
            joints_3d[:, 2] = deepcopy(results['keypoints_2d_visible'])
            results['joints_3d'] = joints_3d
            results['joints_3d_visible'] = np.expand_dims(
                results['keypoints_2d_visible'], axis=1)
        return results


@PIPELINES.register_module()
class ToTensorDual:
    """Convert both POV and 3rd images to tensors."""
    
    def __init__(self, device='cpu'):
        self.device = device
    
    def _to_tensor(self, x):
        return torch.from_numpy(x.astype('float32')).permute(2, 0, 1).to(
            self.device).div_(255.0)
    
    def __call__(self, results: dict) -> dict:
        results['pov_img'] = self._to_tensor(results['pov_img'])
        results['third_img'] = self._to_tensor(results['third_img'])
        return results


@PIPELINES.register_module()
class NormalizeTensorDual:
    """Normalize both POV and 3rd images with ImageNet statistics."""
    
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
    
    def __call__(self, results: dict) -> dict:
        from torchvision.transforms import functional as F
        results['pov_img'] = F.normalize(
            results['pov_img'], mean=self.mean, std=self.std, inplace=True)
        results['third_img'] = F.normalize(
            results['third_img'], mean=self.mean, std=self.std, inplace=True)
        return results


@PIPELINES.register_module()
class CollectDual:
    """Collect and format dual-view data for model input.
    
    Required keys: 'pov_img', 'third_img', 'smplx_params'
    
    Args:
        keys (list): List of keys to collect from results
        meta_keys (tuple): List of meta keys to collect
    """
    
    def __init__(self, keys, meta_keys=()):
        self.keys = keys
        self.meta_keys = meta_keys
    
    def __call__(self, results: dict) -> dict:
        """Collect data from results dict.
        
        Args:
            results (dict): Result dict from pipeline
        
        Returns:
            dict: Collected data ready for DataContainer
        """
        from mmcv.parallel import DataContainer as DC
        
        data = {}
        img_metas = {}
        
        # Collect main keys
        for key in self.keys:
            if key in results:
                # Special handling for smplx_params to ensure proper collation
                if key == 'smplx_params' and isinstance(results[key], dict):
                    # Flatten smplx_params dict into separate keys to avoid recursion
                    # Each SMPLX parameter becomes a separate tensor
                    for param_name, param_value in results[key].items():
                        if isinstance(param_value, torch.Tensor):
                            data[f'smplx_{param_name}'] = param_value
                        elif isinstance(param_value, np.ndarray):
                            data[f'smplx_{param_name}'] = torch.from_numpy(param_value).float()
                        else:
                            # Convert to tensor if possible
                            data[f'smplx_{param_name}'] = torch.tensor(param_value).float()
                else:
                    data[key] = results[key]
        
        # Collect meta keys
        for key in self.meta_keys:
            if key in results:
                img_metas[key] = results[key]
        
        # Wrap meta in DataContainer (cpu_only) to avoid collation issues
        if img_metas:
            data['img_metas'] = DC(img_metas, cpu_only=True)
        
        return data
    
    def __repr__(self):
        return f'{self.__class__.__name__}(keys={self.keys}, meta_keys={self.meta_keys})'
