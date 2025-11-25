#!/usr/bin/env python3
"""
BEDLAM Dual-View数据预处理脚本（含Body + Hand Bbox预计算）

功能：
1. 扫描POV和3rd两个图片文件夹
2. 验证图片配对关系 (每个POV图片必须有对应的3rd图片)
3. 加载SMPLX NPZ标注
4. 使用SMPLX模型前向传播获取3D关节
5. ⭐ 使用MMDetection预计算3rd view图片的body bbox (Faster R-CNN)
6. ⭐ 使用Cascade R-CNN + HRNet预计算POV + 3rd view图片的hand bbox（左手、右手）
7. 对bbox进行SMPLer-X风格处理（sanitize + aspect ratio + padding）
8. 生成包含双视角路径和bbox的PKL文件

新增功能：
- 使用Faster R-CNN检测3rd view图片中的人物body bbox (COCO预训练)
- ⭐ 使用Cascade R-CNN检测POV + 3rd view图片中的手部bbox (OneHand10K专用)
- ⭐ 使用HRNet-w32进行手部bbox精炼和左右手分离
- ⭐ 标记缺失的bbox（body或hand可能因遮挡导致检测失败）
- 应用SMPLer-X的bbox处理流程
- 支持bbox质量评估和可视化
- 自动处理检测失败的情况

手部检测说明：
- Body检测：Faster R-CNN (COCO 80类，person=ID 0)，用于3rd view
- Hand检测：Cascade R-CNN (OneHand10K 1类，hand=ID 0)，用于POV + 3rd view
- Hand精炼：ResNet-50 (OneHand10K数据集)，用于bbox精炼和姿态估计（可选）

输出PKL格式：
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            
            # Body bbox (3rd view only)
            'bbox_3rd': [x, y, w, h],  # 处理后的bbox (XYWH格式)
            'bbox_3rd_raw': [x1, y1, x2, y2, score],  # 原始检测结果 (XYXY格式)
            'bbox_3rd_missing': bool,  # ⭐ body bbox缺失标记
            
            # Hand bbox (POV view) ⭐
            'hand_bbox_pov_left': [x1, y1, x2, y2, score] or None,
            'hand_bbox_pov_right': [x1, y1, x2, y2, score] or None,
            'hand_bbox_pov_left_missing': bool,
            'hand_bbox_pov_right_missing': bool,
            
            # Hand bbox (3rd view) ⭐
            'hand_bbox_3rd_left': [x1, y1, x2, y2, score] or None,
            'hand_bbox_3rd_right': [x1, y1, x2, y2, score] or None,
            'hand_bbox_3rd_left_missing': bool,
            'hand_bbox_3rd_right_missing': bool,
            
            'depth_path': None,
            'seg_path': None,
            'mo2cap2_local_joints': (15, 3),  # Mo2Cap2 子集 (15个关键点)，以pelvis为原点
            'smplx_body_joints': (25, 3),  # SMPLX身体关节 (0-24)，以pelvis为原点
            'left_hand_local_joints': (15, 3),  # 左手关节 (25-39)，以left_wrist为原点 ⭐
            'right_hand_local_joints': (15, 3),  # 右手关节 (40-54)，以right_wrist为原点 ⭐
            'wholebody_local_joints': (55, 3),  # Wholebody (55个关节: 25身体+15左手+15右手，以pelvis为原点，已弃用)
            'smplx_params': {...}
        },
        ...
    ]
}
"""

import os
import sys
import glob
import pickle
import numpy as np
import torch
import cv2
from tqdm import tqdm
import argparse
from pathlib import Path
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# Bbox处理工具函数（基于SMPLer-X实现）
# ============================================================================

def sanitize_bbox(bbox, img_width, img_height):
    """
    边界检查：确保bbox在图像范围内
    
    Args:
        bbox: [x, y, w, h] (XYWH格式)
        img_width: 图像宽度
        img_height: 图像高度
    
    Returns:
        bbox: [x, y, w, h] 或 None（如果无效）
    """
    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    
    # 检查边界
    x1 = np.max((0, x))
    y1 = np.max((0, y))
    x2 = np.min((img_width - 1, x1 + np.max((0, w - 1))))
    y2 = np.min((img_height - 1, y1 + np.max((0, h - 1))))
    
    # 检查有效性
    if w <= 0 or h <= 0:
        return None
    if x2 < x1 or y2 < y1:
        return None
    
    # 更新bbox
    bbox[0] = x1
    bbox[1] = y1
    bbox[2] = x2 - x1
    bbox[3] = y2 - y1
    
    return bbox


def process_bbox(bbox, img_width, img_height, ratio=1.25, aspect_ratio=0.75):
    """
    SMPLer-X风格的bbox处理
    
    步骤：
    1. 边界检查 (sanitize)
    2. 保持宽高比 (aspect ratio = width/height = 192/256 = 0.75)
    3. 扩展bbox (默认1.25倍)
    
    Args:
        bbox: [x, y, w, h] (XYWH格式)
        img_width: 图像宽度
        img_height: 图像高度
        ratio: 扩展比例，默认1.25
        aspect_ratio: 目标宽高比 (width/height)，默认0.75
    
    Returns:
        bbox: [x, y, w, h] 或 None
    """
    # Step 1: 边界检查
    bbox = sanitize_bbox(bbox.copy(), img_width, img_height)
    if bbox is None:
        return None
    
    # Step 2: 保持宽高比
    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    c_x = x + w / 2.
    c_y = y + h / 2.
    
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    
    # Step 3: 扩展bbox
    bbox[2] = w * ratio
    bbox[3] = h * ratio
    bbox[0] = c_x - bbox[2] / 2.
    bbox[1] = c_y - bbox[3] / 2.
    
    return bbox


def assess_bbox_quality(bbox, img_shape, min_size=50, max_size_ratio=0.9):
    """
    评估bbox质量
    
    Args:
        bbox: [x, y, w, h]
        img_shape: (height, width)
        min_size: 最小bbox尺寸（像素）
        max_size_ratio: 最大面积比例
    
    Returns:
        score: 0-1的质量分数
    """
    if bbox is None:
        return 0.0
    
    x, y, w, h = bbox
    img_h, img_w = img_shape[:2]
    
    # 检查尺寸
    if w < min_size or h < min_size:
        return 0.0
    
    # 检查面积比例
    area_ratio = (w * h) / (img_w * img_h)
    if area_ratio > max_size_ratio:
        return 0.5  # 太大可能不准确
    
    # 检查位置（中心位置得分高）
    center_x = x + w / 2
    center_y = y + h / 2
    
    center_x_ratio = abs(center_x - img_w / 2) / (img_w / 2)
    center_y_ratio = abs(center_y - img_h / 2) / (img_h / 2)
    
    center_score = 1.0 - (center_x_ratio + center_y_ratio) / 2 * 0.3
    
    return max(0.0, min(1.0, center_score))


# ============================================================================
# MMDetection检测器（身体bbox）
# ============================================================================

def init_mmdet_detector(det_config=None, det_checkpoint=None, device='cuda'):
    """
    初始化MMDetection检测器
    
    Args:
        det_config: 检测器配置文件路径
        det_checkpoint: 检测器权重文件路径
        device: 'cuda' or 'cpu'
    
    Returns:
        model: MMDet检测器模型
        config: 修改后的完整 config 对象（用于 inference）
    """
    try:
        from mmdet.apis import init_detector
        import mmcv  # 用于加载和修改 config
    except ImportError:
        print("❌ Error: mmdet not installed. Install with: pip install mmdet")
        sys.exit(1)
    
    # 默认使用Faster R-CNN
    if det_config is None:
        # 使用mmdet包内的配置文件
        import mmdet
        mmdet_config_dir = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs')
        det_config = os.path.join(mmdet_config_dir, 'faster_rcnn', 'faster-rcnn_r50_fpn_1x_coco.py')
    
    if det_checkpoint is None:
        det_checkpoint = os.path.join(
            project_root,
            'pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'
        )
    
    # 检查文件是否存在
    if not os.path.exists(det_checkpoint):
        print(f"❌ Error: Detector checkpoint not found: {det_checkpoint}")
        print("Please download Faster R-CNN weights from MMDetection model zoo")
        sys.exit(1)
    
    # 🔧 加载 config 并应用兼容性 patch（针对 mmdet 2.x）
    config = mmcv.Config.fromfile(det_config)
    
    # Patch 1: 解决 test_cfg 重复冲突（如果存在顶层 test_cfg）
    if config.get('test_cfg') is not None and config.model.get('test_cfg') is not None:
        config.model.test_cfg = config.test_cfg  # 合并到 model
        config.test_cfg = None  # 删除顶层
        print("✅ test_cfg conflict fixed for mmdet 2.x!")
    
    # Patch 2: 删除 model 中的 data_preprocessor（mmdet 2.x 不支持，3.x 引入）
    if hasattr(config.model, 'data_preprocessor'):
        del config.model.data_preprocessor
        print("✅ data_preprocessor removed for mmdet 2.x compatibility!")
    
    # Patch 3: 确保 data.test.pipeline 存在（mmdet 2.x inference 需要）
    if config.get('data') is None:
        config.data = mmcv.ConfigDict()
    if config.data.get('test') is None:
        config.data.test = mmcv.ConfigDict()
    if not config.data.test.get('pipeline'):
        # 添加标准 test pipeline（LoadImageFromFile + 基本 transform）
        # 注意：必须使用 ConfigDict 而不是普通 dict，因为 mmdet 2.x inference_detector 需要属性访问
        config.data.test.pipeline = [
            mmcv.ConfigDict(type='LoadImageFromFile'),  # 加载图像
            mmcv.ConfigDict(type='MultiScaleFlipAug',
                 img_scale=(1333, 800),  # 默认 scale
                 flip=False,
                 transforms=[
                     mmcv.ConfigDict(type='Resize', keep_ratio=True),
                     mmcv.ConfigDict(type='RandomFlip'),
                     mmcv.ConfigDict(type='Normalize', mean=[123.675, 116.28, 103.53], 
                          std=[58.395, 57.12, 57.375], to_rgb=True),
                     mmcv.ConfigDict(type='Pad', size_divisor=32),
                     mmcv.ConfigDict(type='ImageToTensor', keys=['img']),
                     mmcv.ConfigDict(type='Collect', keys=['img']),
                 ])
        ]
        print("✅ Standard test pipeline added for mmdet 2.x inference!")
    
    # 🔧 传入修改后的 config 对象（而非路径）
    print(f"   Loading detector: {os.path.basename(det_checkpoint)}")
    model = init_detector(config, det_checkpoint, device=device)
    
    # 返回 model 和 config（用于后续 inference_detector）
    return model, config


def detect_person_bbox_batch(detector, img_paths, conf_thr=0.5, device='cuda', detector_config=None):
    """
    批量检测图片中的人物bbox（GPU加速）
    
    Args:
        detector: MMDet检测器
        img_paths: 图片路径列表
        conf_thr: 置信度阈值
        device: 'cuda' or 'cpu'
        detector_config: mmdet config 对象（用于处理 mmdet 2.x inference）
    
    Returns:
        bboxes: list of bbox [x1, y1, x2, y2, score] 或 None
    """
    try:
        from mmdet.apis import inference_detector
    except ImportError:
        return [None] * len(img_paths)
    
    # 批量读取图像
    imgs = []
    valid_indices = []
    for idx, img_path in enumerate(img_paths):
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is not None:
            imgs.append(img)
            valid_indices.append(idx)
    
    if len(imgs) == 0:
        return [None] * len(img_paths)
    
    # 批量检测（mmdet 2.x 需要 config 对象）
    if detector_config is not None:
        results = inference_detector(detector, imgs)
    else:
        results = inference_detector(detector, imgs)
    
    # 处理结果
    bboxes = [None] * len(img_paths)
    
    for i, result in enumerate(results):
        original_idx = valid_indices[i]
        
        # 处理结果（MMDet 3.x返回DetDataSample对象）
        if hasattr(result, 'pred_instances'):
            # MMDet 3.x格式
            pred_instances = result.pred_instances
            
            # 获取person类别（COCO中person是类别0）
            labels = pred_instances.labels.cpu().numpy()
            scores = pred_instances.scores.cpu().numpy()
            bboxes_raw = pred_instances.bboxes.cpu().numpy()  # [x1, y1, x2, y2]
            
            # 过滤person类别
            person_mask = labels == 0
            if not person_mask.any():
                continue
            
            person_bboxes = bboxes_raw[person_mask]
            person_scores = scores[person_mask]
            
            # 过滤置信度低的检测
            conf_mask = person_scores >= conf_thr
            if not conf_mask.any():
                continue
            
            person_bboxes = person_bboxes[conf_mask]
            person_scores = person_scores[conf_mask]
            
            # 选择置信度最高的bbox
            best_idx = np.argmax(person_scores)
            bbox = np.concatenate([person_bboxes[best_idx], [person_scores[best_idx]]])
            
            bboxes[original_idx] = bbox
        else:
            # 兼容 MMDet 2.x 格式（numpy arrays）
            bbox_result = result
            
            if isinstance(bbox_result, (tuple, list)):
                # 格式: (bbox_result_per_class, segm_result_per_class)
                bbox_result = bbox_result[0]
            
            # 提取person类别的bbox（COCO中类别0是person）
            if isinstance(bbox_result, (list, tuple)) and len(bbox_result) > 0:
                person_bboxes = bbox_result[0]  # 类别0是person
                
                if len(person_bboxes) == 0:
                    continue
                
                # 过滤置信度低的检测
                valid_bboxes = person_bboxes[person_bboxes[:, 4] >= conf_thr]
                
                if len(valid_bboxes) == 0:
                    continue
                
                # 选择置信度最高的bbox
                best_idx = np.argmax(valid_bboxes[:, 4])
                bbox = valid_bboxes[best_idx]  # [x1, y1, x2, y2, score]
                
                bboxes[original_idx] = bbox
    
    return bboxes


def detect_person_bbox(detector, img_path, conf_thr=0.5, device='cuda'):
    """
    检测图片中的人物bbox
    
    Args:
        detector: MMDet检测器
        img_path: 图片路径
        conf_thr: 置信度阈值
        device: 'cuda' or 'cpu'
    
    Returns:
        bbox: [x1, y1, x2, y2, score] (XYXY格式) 或 None
    """
    try:
        from mmdet.apis import inference_detector
    except ImportError:
        print("❌ Error: mmdet not installed")
        return None
    
    # 读取图像
    if not os.path.exists(img_path):
        return None
    
    img = cv2.imread(img_path)
    if img is None:
        return None
    
    # 检测
    result = inference_detector(detector, img)
    
    # 处理结果（MMDet 3.x返回DetDataSample对象）
    if hasattr(result, 'pred_instances'):
        # MMDet 3.x格式
        pred_instances = result.pred_instances
        
        # 获取person类别（COCO中person是类别0）
        labels = pred_instances.labels.cpu().numpy()
        scores = pred_instances.scores.cpu().numpy()
        bboxes = pred_instances.bboxes.cpu().numpy()  # [x1, y1, x2, y2]
        
        # 过滤person类别
        person_mask = labels == 0
        if not person_mask.any():
            return None
        
        person_bboxes = bboxes[person_mask]
        person_scores = scores[person_mask]
        
        # 过滤置信度低的检测
        conf_mask = person_scores >= conf_thr
        if not conf_mask.any():
            return None
        
        person_bboxes = person_bboxes[conf_mask]
        person_scores = person_scores[conf_mask]
        
        # 选择置信度最高的bbox
        best_idx = np.argmax(person_scores)
        bbox = np.concatenate([person_bboxes[best_idx], [person_scores[best_idx]]])
        
        return bbox  # [x1, y1, x2, y2, score]
    else:
        # 旧版本MMDet格式（兼容）
        if isinstance(result, tuple):
            bbox_result, segm_result = result
        else:
            bbox_result = result
        
        # 提取person类别的bbox
        person_bboxes = bbox_result[0]  # 类别0是person
        
        if len(person_bboxes) == 0:
            return None
        
        # 过滤置信度低的检测
        valid_bboxes = person_bboxes[person_bboxes[:, 4] >= conf_thr]
        
        if len(valid_bboxes) == 0:
            return None
        
        # 选择置信度最高的bbox
        best_idx = np.argmax(valid_bboxes[:, 4])
        bbox = valid_bboxes[best_idx]
        
        return bbox  # [x1, y1, x2, y2, score]


def xyxy_to_xywh(bbox_xyxy):
    """
    转换bbox格式: XYXY -> XYWH
    
    Args:
        bbox_xyxy: [x1, y1, x2, y2] 或 [x1, y1, x2, y2, score]
    
    Returns:
        bbox_xywh: [x, y, w, h]
    """
    x1, y1, x2, y2 = bbox_xyxy[0], bbox_xyxy[1], bbox_xyxy[2], bbox_xyxy[3]
    
    x = x1
    y = y1
    w = x2 - x1
    h = y2 - y1
    
    return np.array([x, y, w, h], dtype=np.float32)


# ============================================================================
# MMPose手部检测器（HRNet + Faster R-CNN）
# ============================================================================

def init_hand_detector(device='cuda', det_config=None, det_checkpoint=None, pose_config=None, pose_checkpoint=None):
    """
    初始化手部检测器（Cascade R-CNN，可选HRNet精炼）
    
    使用Cascade R-CNN（基于OneHand10K数据集）检测手部bbox
    
    Args:
        device: 'cuda' or 'cpu'
        det_config: Cascade R-CNN配置文件路径
        det_checkpoint: Cascade R-CNN权重文件路径
        pose_config: HRNet配置文件路径（可选，用于bbox精炼）
        pose_checkpoint: HRNet权重文件路径（可选）
    
    Returns:
        tuple: (det_model, pose_model) 检测器和姿态估计模型（pose_model可能为None）
    """
    try:
        from mmdet.apis import init_detector
    except ImportError:
        print("❌ Error: MMDet not installed.")
        print("   Install with: pip install mmdet")
        return None, None
    
    print(f"   Loading Hand detector (Cascade R-CNN)...")
    
    try:
        # 默认使用修正后的配置和权重
        if det_config is None:
            det_config = 'pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_1class_fixed.py'
        
        if det_checkpoint is None:
            det_checkpoint = 'pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth'
        
        # 检查文件是否存在
        if not os.path.exists(det_config):
            print(f"   ⚠️  Warning: Detector config not found: {det_config}")
            return None, None
        
        if not os.path.exists(det_checkpoint):
            print(f"   ⚠️  Warning: Detector checkpoint not found: {det_checkpoint}")
            return None, None
        
        print(f"   Using detector config: {det_config}")
        print(f"   Using detector checkpoint: {os.path.basename(det_checkpoint)}")
        
        # 初始化检测器（Cascade R-CNN，专用于手部检测）
        det_model = init_detector(det_config, det_checkpoint, device=device)
        print(f"   ✅ Hand bbox detector (Cascade R-CNN) loaded")
        
        # 尝试加载姿态模型（可选，用于bbox精炼）
        pose_model = None
        try:
            from mmpose.apis import init_pose_model
            
            if pose_config is None:
                pose_config = 'pretrained_models/mmpose/res50_onehand10k_256x256_fixed.py'
            
            if pose_checkpoint is None:
                # 尝试多个可能的权重文件名（ResNet-50 OneHand10K）
                possible_checkpoints = [
                    'pretrained_models/mmpose/res50_onehand10k_256x256-e67998f6_20200813.pth',
                    'pretrained_models/mmpose/hrnet_w32_hand5.pth',
                ]
                
                for ckpt in possible_checkpoints:
                    if os.path.exists(ckpt):
                        pose_checkpoint = ckpt
                        break
            
            if pose_config and pose_checkpoint and os.path.exists(pose_config) and os.path.exists(pose_checkpoint):
                print(f"   Using pose config: {pose_config}")
                print(f"   Using pose checkpoint: {os.path.basename(pose_checkpoint)}")
                pose_model = init_pose_model(pose_config, pose_checkpoint, device=device)
                print(f"   ✅ Hand pose model (ResNet-50) loaded (optional, for bbox refinement)")
            else:
                print(f"   ℹ️  Pose model not available, will use Cascade R-CNN bbox directly")
        except Exception as e:
            print(f"   ℹ️  Pose model not loaded: {e}")
            print(f"   Will use Cascade R-CNN bbox directly (still accurate)")
        
        return det_model, pose_model
        
    except Exception as e:
        import traceback
        print(f"   ⚠️  Warning: Failed to initialize hand detector:")
        print(f"   {e}")
        traceback.print_exc()
        print(f"   Will proceed without hand bbox detection")
        return None, None


def detect_hand_bboxes(detector_pose_tuple, img_path, conf_thr=0.5):
    """
    检测图片中的手部bbox（使用HRNet方法）
    
    Args:
        detector_pose_tuple: (det_model, pose_model) 检测器和姿态模型元组
        img_path: 图片路径
        conf_thr: 置信度阈值
    
    Returns:
        dict: {
            'left_hand': [x1, y1, x2, y2, score] or None,
            'right_hand': [x1, y1, x2, y2, score] or None,
            'left_hand_missing': bool,
            'right_hand_missing': bool
        }
    """
    if detector_pose_tuple is None or detector_pose_tuple[0] is None:
        return {
            'left_hand': None,
            'right_hand': None,
            'left_hand_missing': True,
            'right_hand_missing': True
        }
    
    det_model, pose_model = detector_pose_tuple
    
    # 检查图片是否存在
    if not os.path.exists(img_path):
        return {
            'left_hand': None,
            'right_hand': None,
            'left_hand_missing': True,
            'right_hand_missing': True
        }
    
    try:
        import cv2
        from mmdet.apis import inference_detector
        from mmpose.apis import inference_top_down_pose_model
        
        # 读取图像
        img = cv2.imread(img_path)
        if img is None:
            return {
                'left_hand': None,
                'right_hand': None,
                'left_hand_missing': True,
                'right_hand_missing': True
            }
        
        # 第一步：使用Cascade R-CNN检测手部bbox（专用于手部，只有1个类别）
        det_results = inference_detector(det_model, img)
        
        # 处理检测结果（兼容mmdet 2.x和3.x）
        if hasattr(det_results, 'pred_instances'):
            # MMDet 3.x
            hand_bboxes = det_results.pred_instances.bboxes.cpu().numpy()
            hand_scores = det_results.pred_instances.scores.cpu().numpy()
        else:
            # MMDet 2.x - 对于Cascade R-CNN (1个类别: hand)
            # det_results是list，索引0是'hand'类别
            if isinstance(det_results, tuple):
                det_results = det_results[0]
            
            hand_bboxes = []
            hand_scores = []
            
            if isinstance(det_results, list) and len(det_results) > 0:
                # Cascade R-CNN只有1个类别（hand），取第一个类别的结果
                class_dets = det_results[0]  # 索引0 = hand类别
                if len(class_dets) > 0:
                    hand_bboxes = class_dets[:, :4]
                    hand_scores = class_dets[:, 4]
                else:
                    hand_bboxes = np.array([]).reshape(0, 4)
                    hand_scores = np.array([])
            else:
                hand_bboxes = np.array([]).reshape(0, 4)
                hand_scores = np.array([])
        
        # 过滤低置信度
        if len(hand_scores) > 0:
            valid_indices = hand_scores > conf_thr
            hand_bboxes = hand_bboxes[valid_indices]
            hand_scores = hand_scores[valid_indices]
        
        # 如果没有检测到手部，返回缺失
        if len(hand_bboxes) == 0:
            return {
                'left_hand': None,
                'right_hand': None,
                'left_hand_missing': True,
                'right_hand_missing': True
            }
        
        # 第二步（可选）：使用HRNet姿态估计精炼bbox
        # 如果pose_model可用，则进行bbox精炼
        refined_bboxes = hand_bboxes
        if pose_model is not None:
            try:
                from mmpose.apis import inference_top_down_pose_model
                
                pose_results, returned_outputs = inference_top_down_pose_model(
                    pose_model,
                    img,
                    hand_bboxes,
                    bbox_scale=1.25,  # 扩展bbox 25%避免裁剪
                    dataset='OneHand10K',  # 使用OneHand10K数据集（ResNet-50）
                    return_heatmap=False
                )
                
                # 使用精炼后的bbox（如果有）
                if returned_outputs and 'bboxes' in returned_outputs:
                    refined_bboxes = returned_outputs['bboxes']
            except Exception as e:
                # HRNet精炼失败，继续使用Cascade R-CNN的bbox
                pass
        
        # 区分左右手：根据bbox中心的x坐标
        # 在图像坐标系中，x较小的是左手（图像左侧）
        left_hand_bbox = None
        right_hand_bbox = None
        
        for i, bbox in enumerate(refined_bboxes):
            score = hand_scores[i] if i < len(hand_scores) else 0.5
            center_x = (bbox[0] + bbox[2]) / 2
            
            bbox_with_score = np.append(bbox[:4], score)
            
            # 根据x坐标判断左右手
            # 图像左侧（x较小）为左手，右侧（x较大）为右手
            if left_hand_bbox is None:
                left_hand_bbox = (center_x, bbox_with_score)
            elif right_hand_bbox is None:
                right_hand_bbox = (center_x, bbox_with_score)
                # 确保left_hand在左侧，right_hand在右侧
                if left_hand_bbox[0] > right_hand_bbox[0]:
                    left_hand_bbox, right_hand_bbox = right_hand_bbox, left_hand_bbox
            else:
                # 已有两只手，取置信度最高的两个
                if score > left_hand_bbox[1][4]:
                    if center_x < right_hand_bbox[0]:
                        left_hand_bbox = (center_x, bbox_with_score)
                    else:
                        right_hand_bbox = (center_x, bbox_with_score)
                elif score > right_hand_bbox[1][4]:
                    if center_x > left_hand_bbox[0]:
                        right_hand_bbox = (center_x, bbox_with_score)
                    else:
                        left_hand_bbox = (center_x, bbox_with_score)
        
        # 提取bbox（去掉center_x辅助信息）
        left_hand_final = left_hand_bbox[1] if left_hand_bbox is not None else None
        right_hand_final = right_hand_bbox[1] if right_hand_bbox is not None else None
        
        return {
            'left_hand': left_hand_final,
            'right_hand': right_hand_final,
            'left_hand_missing': left_hand_final is None,
            'right_hand_missing': right_hand_final is None
        }
        
    except Exception as e:
        # 检测失败，标记为缺失
        print(f"   ⚠️ Hand detection failed for {img_path}: {e}")
        return {
            'left_hand': None,
            'right_hand': None,
            'left_hand_missing': True,
            'right_hand_missing': True
        }


def detect_hand_bboxes_batch(detector_pose_tuple, img_paths, conf_thr=0.5):
    """
    批量检测手部bbox（逐张处理以保证稳定性）
    
    Args:
        detector_pose_tuple: (det_model, pose_model) 检测器和姿态模型元组
        img_paths: 图片路径列表
        conf_thr: 置信度阈值
    
    Returns:
        list of dict: 每张图片的检测结果
    """
    if detector_pose_tuple is None or detector_pose_tuple[0] is None:
        return [{
            'left_hand': None,
            'right_hand': None,
            'left_hand_missing': True,
            'right_hand_missing': True
        }] * len(img_paths)
    
    results = []
    
    # 逐张处理
    for img_path in img_paths:
        result = detect_hand_bboxes(detector_pose_tuple, img_path, conf_thr)
        results.append(result)
    
    return results


# ============================================================================
# SMPLX模型加载和前向传播
# ============================================================================

def load_smplx_model(smplx_model_dir, gender='neutral', device='cuda'):
    """加载SMPLX模型"""
    try:
        import smplx
    except ImportError:
        print("❌ Error: smplx library not found. Install with: pip install smplx")
        sys.exit(1)
    
    if smplx_model_dir.endswith('/smplx') or smplx_model_dir.endswith('\\smplx'):
        model_path = os.path.dirname(smplx_model_dir)
    else:
        model_path = smplx_model_dir
    
    model = smplx.create(
        model_path=model_path,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False,
        flat_hand_mean=True,
        use_hands=True,
        use_face=True,
    ).to(device)
    
    return model


def smplx_forward(smplx_model, smplx_params, device='cuda'):
    """
    SMPLX前向传播，获取3D关节位置
    
    ⭐⭐⭐ 重要更新：使用真实的 global_orient（包含Yaw旋转） ⭐⭐⭐
    
    修改历史：
    - 之前版本：强制 global_orient=0 以对齐训练时的FK（仅用于局部坐标）
    - 当前版本：使用完整的 global_orient，包括：
      * 第0维和第2维：从NPZ数据直接获取
      * 第1维（Y轴旋转/Yaw）：从CSV的Yaw角度转换而来
    
    这样GT和预测的3D joints都在全局坐标系中，包含真实的全局旋转。
    
    Args:
        smplx_model: SMPLX模型
        smplx_params: dict包含 body_pose, betas, global_orient, transl, hand_pose等
                     注意：global_orient应已经包含正确的Yaw旋转（第1维）
        device: 'cuda' or 'cpu'
    
    Returns:
        joints_3d: (127, 3) numpy array, SMPLX 3D关节位置（全局坐标系）
    """
    # 转换为tensor并移到设备
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(device)
        return x
    
    # ⭐ 使用真实的 global_orient（包含Yaw旋转）
    global_orient = to_tensor(smplx_params['global_orient']).reshape(1, -1)
    
    # SMPLX前向
    output = smplx_model(
        body_pose=to_tensor(smplx_params['body_pose']).reshape(1, -1),
        betas=to_tensor(smplx_params['betas']).unsqueeze(0),
        global_orient=global_orient,  # ⭐ 使用真实值，不再强制为0
        transl=to_tensor(smplx_params['transl']).unsqueeze(0),
        jaw_pose=to_tensor(smplx_params.get('jaw_pose', np.zeros(3))).reshape(1, -1),
        leye_pose=to_tensor(smplx_params.get('left_eye_pose', np.zeros(3))).reshape(1, -1),
        reye_pose=to_tensor(smplx_params.get('right_eye_pose', np.zeros(3))).reshape(1, -1),
        left_hand_pose=to_tensor(smplx_params.get('left_hand_pose', np.zeros(45))).reshape(1, -1),
        right_hand_pose=to_tensor(smplx_params.get('right_hand_pose', np.zeros(45))).reshape(1, -1),
        return_verts=False,
        return_full_pose=False,
    )
    
    joints_3d = output.joints[0].detach().cpu().numpy()
    return joints_3d


def extract_mo2cap2_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Mo2Cap2的15个身体关节
    
    Mo2Cap2关节定义（基于mmpose/data/keypoints_mapping/mo2cap2.py）:
    0: neck, 1: right_shoulder, 2: right_elbow, 3: right_wrist,
    4: left_shoulder, 5: left_elbow, 6: left_wrist,
    7: right_hip, 8: right_knee, 9: right_ankle, 10: right_foot,
    11: left_hip, 12: left_knee, 13: left_ankle, 14: left_foot
    
    SMPLX关节定义（基于mmpose/data/keypoints_mapping/smplx.py）:
    0: pelvis, 1: left_hip, 2: right_hip, 3: spine1, 4: left_knee,
    5: right_knee, 6: spine2, 7: left_ankle, 8: right_ankle, 9: spine3,
    10: left_foot, 11: right_foot, 12: neck, 13: left_collar, 14: right_collar,
    15: head, 16: left_shoulder, 17: right_shoulder, 18: left_elbow,
    19: right_elbow, 20: left_wrist, 21: right_wrist, ...
    """
    # SMPLX到Mo2Cap2的正确映射（基于关节名称匹配）
    mo2cap2_from_smplx_mapping = [
        12,  # Mo2Cap2[0]: neck          <- SMPLX[12]: neck
        17,  # Mo2Cap2[1]: right_shoulder <- SMPLX[17]: right_shoulder
        19,  # Mo2Cap2[2]: right_elbow    <- SMPLX[19]: right_elbow
        21,  # Mo2Cap2[3]: right_wrist    <- SMPLX[21]: right_wrist
        16,  # Mo2Cap2[4]: left_shoulder  <- SMPLX[16]: left_shoulder
        18,  # Mo2Cap2[5]: left_elbow     <- SMPLX[18]: left_elbow
        20,  # Mo2Cap2[6]: left_wrist     <- SMPLX[20]: left_wrist
         2,  # Mo2Cap2[7]: right_hip      <- SMPLX[2]:  right_hip
         5,  # Mo2Cap2[8]: right_knee     <- SMPLX[5]:  right_knee
         8,  # Mo2Cap2[9]: right_ankle    <- SMPLX[8]:  right_ankle
        11,  # Mo2Cap2[10]: right_foot    <- SMPLX[11]: right_foot
         1,  # Mo2Cap2[11]: left_hip      <- SMPLX[1]:  left_hip
         4,  # Mo2Cap2[12]: left_knee     <- SMPLX[4]:  left_knee
         7,  # Mo2Cap2[13]: left_ankle    <- SMPLX[7]:  left_ankle
        10,  # Mo2Cap2[14]: left_foot     <- SMPLX[10]: left_foot
    ]
    
    mo2cap2_joints = smplx_joints[mo2cap2_from_smplx_mapping]  # (15, 3)
    
    # 转换为local坐标：减去pelvis (index 0)，使根关节在原点
    pelvis_pos = smplx_joints[0]  # (3,)
    mo2cap2_joints = mo2cap2_joints - pelvis_pos  # 广播减法
    
    return mo2cap2_joints


def extract_wholebody_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Wholebody 55个关节（严格对齐mmpose/data/keypoints_mapping/smplx.py前55个）
    
    包含：
    - 0-24: 身体25个关节 (pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes)
    - 25-39: 左手15个关节 (left_index/middle/pinky/ring/thumb各3个，共15个)
    - 40-54: 右手15个关节 (right_index/middle/pinky/ring/thumb各3个，共15个)
    
    总计：55个关节
    
    ⚠️ 已弃用：建议使用 extract_body_joints, extract_left_hand_local_joints, extract_right_hand_local_joints
    """
    # 直接取前55个关节，SMPLX FK输出中这55个是完整的wholebody表示
    # 0-24: 身体 (25个)
    # 25-39: 左手 (15个)
    # 40-54: 右手 (15个)
    wholebody_indices = list(range(55))
    
    wholebody_joints = smplx_joints[wholebody_indices]  # (55, 3)
    
    # 转换为local坐标：减去pelvis (index 0)，使根关节在原点
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos  # 广播减法
    
    return wholebody_joints


def extract_body_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取身体25个关节（索引 0-24）
    
    ⭐ 重要：先对所有55个关节做pelvis局部化，再提取body部分，确保数据一致性 ⭐
    
    包含：
    - pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes
    
    Returns:
        smplx_body_joints: (25, 3) numpy array，以pelvis为原点的局部坐标系
    """
    # 提取前55个关节（wholebody）
    wholebody_joints = smplx_joints[:55].copy()  # (55, 3) 显式拷贝，避免修改原数组
    
    # 转换为pelvis局部坐标系（对所有55个关节）
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos  # 广播减法
    
    # 提取身体部分（前25个关节）
    smplx_body_joints = wholebody_joints[:25]  # (25, 3)
    
    return smplx_body_joints


def extract_left_hand_local_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取左手15个关节（索引 25-39）
    
    ⭐ 重要：返回的是以left_wrist为原点的局部坐标系 ⭐
    ⭐ 先对所有55个关节做pelvis局部化，再对手部做wrist局部化 ⭐
    
    包含：
    - left_index/middle/pinky/ring/thumb各3个关节（MCP, PIP, DIP），共15个
    
    Returns:
        left_hand_local_joints: (15, 3) numpy array，以left_wrist (index 20)为原点的局部坐标系
    """
    # 提取前55个关节（wholebody）
    wholebody_joints = smplx_joints[:55].copy()  # (55, 3) 显式拷贝
    
    # 第一步：转换为pelvis局部坐标系
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos
    
    # 第二步：提取左手关节（索引 25-39）
    left_hand_joints = wholebody_joints[25:40]  # (15, 3)
    
    # 第三步：转换为left_wrist局部坐标系
    left_wrist_local = wholebody_joints[20]  # left_wrist在pelvis局部坐标系中的位置
    left_hand_local_joints = left_hand_joints - left_wrist_local
    
    return left_hand_local_joints


def extract_right_hand_local_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取右手15个关节（索引 40-54）
    
    ⭐ 重要：返回的是以right_wrist为原点的局部坐标系 ⭐
    ⭐ 先对所有55个关节做pelvis局部化，再对手部做wrist局部化 ⭐
    
    包含：
    - right_index/middle/pinky/ring/thumb各3个关节（MCP, PIP, DIP），共15个
    
    Returns:
        right_hand_local_joints: (15, 3) numpy array，以right_wrist (index 21)为原点的局部坐标系
    """
    # 提取前55个关节（wholebody）
    wholebody_joints = smplx_joints[:55].copy()  # (55, 3) 显式拷贝
    
    # 第一步：转换为pelvis局部坐标系
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos
    
    # 第二步：提取右手关节（索引 40-54）
    right_hand_joints = wholebody_joints[40:55]  # (15, 3)
    
    # 第三步：转换为right_wrist局部坐标系
    right_wrist_local = wholebody_joints[21]  # right_wrist在pelvis局部坐标系中的位置
    right_hand_local_joints = right_hand_joints - right_wrist_local
    
    return right_hand_local_joints


# ============================================================================
# 图片扫描和配对
# ============================================================================

def parse_filename(filename):
    """
    解析文件名，提取序列号和帧号
    
    格式: seq_XXXXXX_frame_YYYY_ego.png 或 seq_XXXXXX_frame_YYYY_3rd.png
    
    Returns:
        (seq_num, frame_num) or None
    """
    try:
        parts = filename.replace('.png', '').split('_')
        if len(parts) >= 4 and parts[0] == 'seq' and parts[2] == 'frame':
            seq_num = parts[1]
            frame_num = parts[3]
            return (seq_num, frame_num)
    except:
        pass
    return None


def scan_image_pairs(pov_img_dir, third_img_dir):
    """
    扫描POV和3rd图片文件夹，找到配对的图片
    
    Returns:
        paired_images: list of dict
            [
                {
                    'pov_path': 'seq_000000_frame_0002_ego.png',
                    '3rd_path': 'seq_000000_frame_0002_3rd.png',
                    'seq_num': '000000',
                    'frame_num': '0002'
                },
                ...
            ]
    """
    print("\n" + "=" * 80)
    print("🔍 扫描图片文件夹")
    print("=" * 80)
    
    # 扫描POV图片
    pov_images = sorted(glob.glob(os.path.join(pov_img_dir, '*.png')))
    print(f"📊 Found {len(pov_images)} POV images")
    
    # 扫描3rd图片
    third_images = sorted(glob.glob(os.path.join(third_img_dir, '*.png')))
    print(f"📊 Found {len(third_images)} 3rd-person images")
    
    # 解析POV图片
    pov_dict = {}  # (seq, frame) -> filename
    for img_path in pov_images:
        filename = os.path.basename(img_path)
        parsed = parse_filename(filename)
        if parsed:
            pov_dict[parsed] = filename
    
    # 解析3rd图片
    third_dict = {}  # (seq, frame) -> filename
    for img_path in third_images:
        filename = os.path.basename(img_path)
        parsed = parse_filename(filename)
        if parsed:
            third_dict[parsed] = filename
    
    # 找到配对的图片
    paired_images = []
    pov_keys = set(pov_dict.keys())
    third_keys = set(third_dict.keys())
    common_keys = pov_keys & third_keys
    
    print(f"\n📋 Image pairing statistics:")
    print(f"   POV images parsed: {len(pov_keys)}")
    print(f"   3rd images parsed: {len(third_keys)}")
    print(f"   ✅ Matched pairs: {len(common_keys)}")
    print(f"   ⚠️  POV-only: {len(pov_keys - third_keys)}")
    print(f"   ⚠️  3rd-only: {len(third_keys - pov_keys)}")
    
    if len(common_keys) == 0:
        print("❌ Error: No matched pairs found!")
        sys.exit(1)
    
    # 构建配对列表
    for (seq_num, frame_num) in sorted(common_keys):
        paired_images.append({
            'pov_path': pov_dict[(seq_num, frame_num)],
            '3rd_path': third_dict[(seq_num, frame_num)],
            'seq_num': seq_num,
            'frame_num': frame_num,
        })
    
    print(f"\n✅ Total matched pairs: {len(paired_images)}")
    print(f"   Sample pair: {paired_images[0]['pov_path']} <-> {paired_images[0]['3rd_path']}")
    
    return paired_images


# ============================================================================
# SMPLX标注加载
# ============================================================================

def load_smplx_annotations(smplx_dir, paired_images):
    """
    加载SMPLX标注文件
    
    Returns:
        seq_data_dict: dict
            {
                'seq_num': {
                    'betas': (10,),
                    'poses': (N_frames, 165),
                    'global_ori': (N_frames, 3),
                    'trans': (N_frames, 3),
                    'gender': 'male' or 'female',
                },
                ...
            }
    """
    print("\n" + "=" * 80)
    print("📦 加载SMPLX标注文件")
    print("=" * 80)
    
    # 找到所有需要的序列
    seq_nums = sorted(set([pair['seq_num'] for pair in paired_images]))
    print(f"📊 Found {len(seq_nums)} unique sequences")
    
    seq_data_dict = {}
    
    for seq_num in tqdm(seq_nums, desc="Loading NPZ files"):
        npz_path = os.path.join(smplx_dir, f"seq_{seq_num}.npz")
        
        if not os.path.exists(npz_path):
            print(f"⚠️  Warning: NPZ file not found: {npz_path}")
            continue
        
        try:
            data = np.load(npz_path, allow_pickle=True)
            
            # 提取数据
            seq_data = {
                'betas': data['betas'],
                'poses': data['poses'],
                'global_ori': data['global_ori'],
                'trans': data['trans'],
                'gender': str(data['gender']),
            }
            
            # 确保数据格式正确
            if isinstance(seq_data['betas'], list):
                seq_data['betas'] = np.array(seq_data['betas'], dtype=np.float32)
            if isinstance(seq_data['poses'], list):
                seq_data['poses'] = np.array(seq_data['poses'], dtype=np.float32)
            if isinstance(seq_data['global_ori'], list):
                seq_data['global_ori'] = np.array(seq_data['global_ori'], dtype=np.float32)
            if isinstance(seq_data['trans'], list):
                seq_data['trans'] = np.array(seq_data['trans'], dtype=np.float32)
            
            seq_data_dict[seq_num] = seq_data
            
        except Exception as e:
            print(f"❌ Error loading {npz_path}: {e}")
            continue
    
    print(f"✅ Successfully loaded {len(seq_data_dict)} sequences")
    
    return seq_data_dict


# ============================================================================
# CSV解析：获取每个sequence的Yaw旋转初始化
# ============================================================================

def parse_yaw_from_csv(csv_path):
    """
    从CSV文件中解析每个sequence的Yaw旋转角度
    
    CSV格式（每两行一组）：
    1,Group,None,0.0,0.0,100.0,0.0,0.0,0.0,sequence_name=seq_000000;frames=264;camera_hfov=65.470451
    2,Body,male_37_nl_6248_0016,370.06,99.78,0.0,40.08,0.0,0.0,start_frame=1;texture_body=...
    
    关注：
    - Group行的Comment列中的sequence_name
    - Body行的Yaw列（单位：度，范围0-360，顺时针为正）
    
    Args:
        csv_path: CSV文件路径
    
    Returns:
        dict: {sequence_name: yaw_degrees}
              例如 {'seq_000000': 40.08, 'seq_000001': 279.09, ...}
    """
    import csv
    import re
    
    if not os.path.exists(csv_path):
        print(f"⚠️  Warning: CSV file not found: {csv_path}")
        return {}
    
    print(f"\n📄 解析CSV文件: {csv_path}")
    
    yaw_map = {}
    current_sequence = None
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                row_type = row.get('Type', '')
                
                if row_type == 'Group':
                    # 解析sequence_name
                    comment = row.get('Comment', '')
                    match = re.search(r'sequence_name=([^;]+)', comment)
                    if match:
                        current_sequence = match.group(1)
                
                elif row_type == 'Body' and current_sequence is not None:
                    # 读取Yaw角度
                    yaw_str = row.get('Yaw', '0.0')
                    try:
                        yaw_degrees = float(yaw_str)
                        yaw_map[current_sequence] = yaw_degrees
                    except ValueError:
                        print(f"⚠️  Warning: Invalid Yaw value for {current_sequence}: {yaw_str}")
                        yaw_map[current_sequence] = 0.0
                    
                    current_sequence = None  # 重置，等待下一个Group
        
        print(f"✅ 成功解析 {len(yaw_map)} 个sequence的Yaw角度")
        
        # 显示前5个示例
        print("\n📊 Yaw角度示例（前5个）:")
        for i, (seq, yaw) in enumerate(list(yaw_map.items())[:5]):
            print(f"   {seq}: {yaw:.2f}°")
        if len(yaw_map) > 5:
            print(f"   ... 还有 {len(yaw_map) - 5} 个")
        
        return yaw_map
    
    except Exception as e:
        print(f"❌ 解析CSV失败: {e}")
        return {}


def convert_yaw_to_global_orient_y(yaw_degrees):
    """
    将CSV中的Yaw角度转换为SMPLX global_orient的第二维（Y轴旋转）
    
    转换规则：
    1. CSV的Yaw: 度数，0-360，俯视顺时针为正
    2. SMPLX global_orient[1]: 弧度，逆时针为正
    3. 转换公式: global_orient_y = -yaw_degrees * pi / 180
    4. 归一化到 [-pi, pi]
    
    Args:
        yaw_degrees: Yaw角度（度数，0-360）
    
    Returns:
        float: global_orient的Y轴分量（弧度，[-pi, pi]）
    """
    # 转换为弧度并取负（因为坐标系方向相反）
    yaw_rad = -np.deg2rad(yaw_degrees)
    
    # 归一化到 [-pi, pi]
    yaw_rad = np.arctan2(np.sin(yaw_rad), np.cos(yaw_rad))
    
    return yaw_rad


# ============================================================================
# 读取已有PKL并构建bbox映射
# ============================================================================

def load_existing_bbox_map(pkl_path):
    """
    从已有PKL文件中加载bbox映射
    
    Args:
        pkl_path: 已有PKL文件路径
    
    Returns:
        bbox_map: dict, key='3rd_img_path', value={'bbox_3rd': ..., 'bbox_3rd_raw': ..., 'bbox_quality': ...}
    """
    if not os.path.exists(pkl_path):
        print(f"   ⚠️  Existing PKL not found: {pkl_path}")
        return {}
    
    print(f"\n📂 加载已有PKL文件: {pkl_path}")
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        data_list = data.get('data_list', [])
        print(f"   ✅ 已加载 {len(data_list)} 条已有数据")
        
        # 构建bbox映射表 (以3rd_img_path为key)
        bbox_map = {}
        for item in data_list:
            img_path = item.get('3rd_img_path')
            if img_path and 'bbox_3rd' in item:
                bbox_map[img_path] = {
                    'bbox_3rd': item['bbox_3rd'],
                    'bbox_3rd_raw': item.get('bbox_3rd_raw'),
                    'bbox_quality': item.get('bbox_quality', 0.0),
                }
        
        print(f"   📊 Bbox缓存: {len(bbox_map)} 条")
        return bbox_map
    
    except Exception as e:
        print(f"   ❌ 加载PKL失败: {e}")
        return {}


# ============================================================================
# 主处理流程
# ============================================================================

def process_dual_view_data_with_bbox(
    paired_images, 
    seq_data_dict, 
    smplx_models, 
    detector,
    third_img_dir,
    pov_img_dir,  # ⭐ 新增：POV图片目录
    hand_detector=None,  # ⭐ 新增：手部检测器
    device='cuda',
    conf_thr=0.5,
    hand_conf_thr=0.3,  # ⭐ 新增：手部检测置信度阈值
    bbox_ratio=1.25,
    visualize=False,
    vis_output_dir=None,
    checkpoint_path=None,
    save_interval=1000,
    batch_size=8,
    detector_config=None,
    existing_bbox_map=None,
    yaw_map=None  # ⭐ 新增：每个sequence的Yaw角度映射
):
    """
    处理双视角数据，生成训练用的PKL格式（包含body和hand bbox）
    
    ⭐ 支持增量处理：
    - 如果提供 existing_bbox_map，则对已存在的图片复用bbox，只检测新图片的bbox
    - 所有关节位置（joint pos GT）都会重新计算，确保一致性
    
    ⭐ 支持global_orient修正：
    - 如果提供 yaw_map，则使用CSV中的Yaw角度修正global_orient第1维（Y轴旋转）
    - global_orient[0,2]维从NPZ获取，第1维 = NPZ值 + CSV_Yaw转换值
    
    ⭐ 支持手部bbox检测：
    - 使用RTMPose检测POV和3rd view的左右手bbox
    - 标记缺失的手部（遮挡或检测失败）
    
    Args:
        paired_images: 配对的图片列表
        seq_data_dict: 序列SMPLX数据
        smplx_models: SMPLX模型字典 {'male': model, 'female': model}
        detector: MMDet检测器（body bbox）
        third_img_dir: 3rd view图片目录
        pov_img_dir: POV图片目录
        hand_detector: MMPose手部检测器（可选）
        device: 'cuda' or 'cpu'
        conf_thr: body检测置信度阈值
        hand_conf_thr: hand检测置信度阈值
        bbox_ratio: bbox扩展比例
        visualize: 是否可视化bbox
        vis_output_dir: 可视化输出目录
        checkpoint_path: checkpoint文件路径（用于断点续传）
        save_interval: 自动保存间隔（帧数）
        batch_size: bbox检测批量大小（GPU加速）
        detector_config: mmdet config 对象（用于 mmdet 2.x 兼容性）
        existing_bbox_map: dict, 已有bbox映射 (key='3rd_img_path', value={'bbox_3rd': ..., 'bbox_3rd_raw': ..., 'bbox_quality': ...})
        yaw_map: dict, 每个sequence的Yaw角度 (key='seq_000000', value=yaw_degrees)
    
    Returns:
        data_list: list of dict
    """
    print("\n" + "=" * 80)
    print("🔄 处理双视角数据（含Bbox预计算）")
    print("=" * 80)
    print(f"   Batch size: {batch_size} (GPU加速)")
    
    # ⭐ 检查是否使用增量模式
    if existing_bbox_map:
        print(f"   ✨ 增量模式: 复用 {len(existing_bbox_map)} 个已有bbox")
    
    # 尝试从checkpoint恢复
    start_idx = 0
    data_list = []
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"\n📂 发现checkpoint文件: {checkpoint_path}")
        try:
            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)
            
            data_list = checkpoint_data.get('data_list', [])
            start_idx = checkpoint_data.get('processed_count', 0)
            
            print(f"   ✅ 已恢复 {len(data_list)} 条数据")
            print(f"   📍 将从第 {start_idx} 帧开始继续处理")
            print(f"   ⏭️  剩余 {len(paired_images) - start_idx} 帧")
        except Exception as e:
            print(f"   ⚠️  加载checkpoint失败: {e}")
            print(f"   🔄 将从头开始处理")
            start_idx = 0
            data_list = []
    else:
        print(f"   📍 从头开始处理")
    
    processed_count = start_idx
    skipped_count = 0
    bbox_failed_count = 0
    bbox_quality_stats = []
    
    # 可视化准备
    if visualize and vis_output_dir:
        os.makedirs(vis_output_dir, exist_ok=True)
        print(f"   Visualization output: {vis_output_dir}")
    
    # checkpoint目录
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    # 只处理未处理的部分
    remaining_images = paired_images[start_idx:]
    
    # ⭐ 增量bbox检测：检查哪些图片需要重新检测
    print("\n" + "=" * 80)
    print("🔍 准备bbox检测 (增量模式)")
    print("=" * 80)
    
    # 构建映射：索引 -> bbox数据 (None表示需要检测)
    bbox_results = []
    images_to_detect = []
    detect_indices = []
    
    for idx, pair in enumerate(remaining_images):
        img_path = pair['3rd_path']
        
        # 检查是否有缓存的bbox
        if existing_bbox_map and img_path in existing_bbox_map:
            # 复用已有bbox
            cached_bbox = existing_bbox_map[img_path]
            bbox_results.append(cached_bbox)
        else:
            # 需要检测
            bbox_results.append(None)
            images_to_detect.append(os.path.join(third_img_dir, img_path))
            detect_indices.append(idx)
    
    reused_count = sum([1 for b in bbox_results if b is not None])
    new_detect_count = len(images_to_detect)
    
    print(f"   ✅ 复用已有bbox: {reused_count} 张")
    print(f"   🔍 需要检测新bbox: {new_detect_count} 张")
    
    # 批量检测新图片的bbox
    if new_detect_count > 0:
        print(f"\n   🚀 开始批量检测新图片bbox...")
        all_new_bboxes = []
        
        for batch_start in tqdm(range(0, len(images_to_detect), batch_size), desc="Detecting new bboxes"):
            batch_end = min(batch_start + batch_size, len(images_to_detect))
            batch_paths = images_to_detect[batch_start:batch_end]
            
            batch_bboxes = detect_person_bbox_batch(detector, batch_paths, conf_thr=conf_thr, device=device, detector_config=detector_config)
            all_new_bboxes.extend(batch_bboxes)
        
        # 将新检测的bbox填入结果列表
        for det_idx, bbox_raw in zip(detect_indices, all_new_bboxes):
            # 需要处理 bbox_raw（XYXY格式）并封装为与缓存格式一致的结构
            # 注意：此时还未经过 process_bbox，所以只存储原始检测结果
            # 真正的 process_bbox 会在下面的主循环中统一处理
            bbox_results[det_idx] = {'bbox_3rd_raw': bbox_raw, 'bbox_3rd': None, 'bbox_quality': None}
        
        print(f"   ✅ 新bbox检测完成!")
    else:
        print(f"   ✨ 全部bbox已缓存，跳过检测!")
    
    # ⭐ 手部bbox检测（POV + 3rd view）
    print("\n" + "=" * 80)
    print("✋ 准备手部bbox检测（POV + 3rd view）")
    print("=" * 80)
    
    hand_bbox_results_pov = []
    hand_bbox_results_3rd = []
    
    if hand_detector is not None:
        print("   🤚 开始检测手部bbox...")
        
        # 检测POV view的手部bbox
        pov_images_to_detect = [os.path.join(pov_img_dir, pair['pov_path']) for pair in remaining_images]
        print(f"   🔍 检测POV view手部 ({len(pov_images_to_detect)}张)...")
        for img_path in tqdm(pov_images_to_detect, desc="Detecting POV hands"):
            hand_result = detect_hand_bboxes(hand_detector, img_path, conf_thr=hand_conf_thr)
            hand_bbox_results_pov.append(hand_result)
        
        # 检测3rd view的手部bbox
        third_images_to_detect = [os.path.join(third_img_dir, pair['3rd_path']) for pair in remaining_images]
        print(f"   🔍 检测3rd view手部 ({len(third_images_to_detect)}张)...")
        for img_path in tqdm(third_images_to_detect, desc="Detecting 3rd hands"):
            hand_result = detect_hand_bboxes(hand_detector, img_path, conf_thr=hand_conf_thr)
            hand_bbox_results_3rd.append(hand_result)
        
        # 统计手部检测结果
        pov_left_detected = sum([1 for r in hand_bbox_results_pov if not r['left_hand_missing']])
        pov_right_detected = sum([1 for r in hand_bbox_results_pov if not r['right_hand_missing']])
        third_left_detected = sum([1 for r in hand_bbox_results_3rd if not r['left_hand_missing']])
        third_right_detected = sum([1 for r in hand_bbox_results_3rd if not r['right_hand_missing']])
        
        print(f"\n   📊 手部检测统计:")
        print(f"      POV view - 左手检出: {pov_left_detected}/{len(hand_bbox_results_pov)} ({pov_left_detected/len(hand_bbox_results_pov)*100:.1f}%)")
        print(f"      POV view - 右手检出: {pov_right_detected}/{len(hand_bbox_results_pov)} ({pov_right_detected/len(hand_bbox_results_pov)*100:.1f}%)")
        print(f"      3rd view - 左手检出: {third_left_detected}/{len(hand_bbox_results_3rd)} ({third_left_detected/len(hand_bbox_results_3rd)*100:.1f}%)")
        print(f"      3rd view - 右手检出: {third_right_detected}/{len(hand_bbox_results_3rd)} ({third_right_detected/len(hand_bbox_results_3rd)*100:.1f}%)")
    else:
        print("   ⚠️  手部检测器未初始化，跳过手部bbox检测")
        # 填充空结果
        for _ in remaining_images:
            hand_bbox_results_pov.append({
                'left_hand': None,
                'right_hand': None,
                'left_hand_missing': True,
                'right_hand_missing': True
            })
            hand_bbox_results_3rd.append({
                'left_hand': None,
                'right_hand': None,
                'left_hand_missing': True,
                'right_hand_missing': True
            })
    
    # 现在逐帧处理数据和关节（所有关节都重新计算）
    print("\n" + "=" * 80)
    print("🔄 处理关节数据（重新计算所有关节GT）")
    print("=" * 80)
    
    for idx, (pair, bbox_data, hand_pov, hand_3rd) in enumerate(tqdm(zip(remaining_images, bbox_results, hand_bbox_results_pov, hand_bbox_results_3rd), desc="Processing frames", initial=start_idx, total=len(paired_images))):
        seq_num = pair['seq_num']
        frame_num = pair['frame_num']
        
        # 检查序列数据是否存在
        if seq_num not in seq_data_dict:
            skipped_count += 1
            continue
        
        seq_data = seq_data_dict[seq_num]
        frame_id = int(frame_num)
        
        # 检查帧号是否有效
        if frame_id >= len(seq_data['poses']):
            skipped_count += 1
            continue
        
        # 提取该帧的SMPLX参数
        gender = seq_data['gender']
        if gender not in ['male', 'female']:
            skipped_count += 1
            continue
        
        # BEDLAM poses结构（165维，per frame）：
        # [0:3]   = global_orient副本（冗余，使用单独的global_ori字段）
        # [3:66]  = body_pose (63维, 21个body joints * 3)
        # [66:69] = jaw_pose (3维)
        # [69:72] = left_eye_pose (3维)
        # [72:75] = right_eye_pose (3维)
        # [75:120] = left_hand_pose (45维, MANO PCA系数)
        # [120:165] = right_hand_pose (45维, MANO PCA系数)
        poses_frame = seq_data['poses'][frame_id].astype(np.float32)
        
        # ⭐ 构建global_orient：结合NPZ数据和CSV的Yaw旋转
        # 1. 从NPZ获取原始global_orient (3,)
        global_orient_npz = seq_data['global_ori'][frame_id].astype(np.float32)  # shape: (3,)
        
        # 2. 如果有yaw_map，修正第1维（Y轴旋转）
        # ⚠️ 注意：seq_num是'000000'，yaw_map的key是'seq_000000'
        seq_key = f"seq_{seq_num}"  # 添加前缀
        if yaw_map and seq_key in yaw_map:
            yaw_degrees = yaw_map[seq_key]
            yaw_offset_rad = convert_yaw_to_global_orient_y(yaw_degrees)
            
            # 叠加Yaw偏移到第1维
            global_orient_corrected = global_orient_npz.copy()
            global_orient_corrected[1] = global_orient_npz[1] + yaw_offset_rad
            
            # 归一化第1维到 [-pi, pi]
            global_orient_corrected[1] = np.arctan2(
                np.sin(global_orient_corrected[1]), 
                np.cos(global_orient_corrected[1])
            )
        else:
            # 没有Yaw信息，使用原始值
            global_orient_corrected = global_orient_npz
            print(f"   ⚠️  Error: Missing Yaw info for sequence seq_{seq_num}, cannot correct global_orient!")
            exit(1)
        
        smplx_params = {
            'body_pose': poses_frame[3:66],          # (63,) 身体姿势
            'betas': seq_data['betas'].astype(np.float32),
            'global_orient': global_orient_corrected,  # ⭐ 使用修正后的global_orient
            'transl': seq_data['trans'][frame_id].astype(np.float32),
            'jaw_pose': poses_frame[66:69],          # (3,) 下巴姿势
            'left_eye_pose': poses_frame[69:72],     # (3,) 左眼姿势
            'right_eye_pose': poses_frame[72:75],    # (3,) 右眼姿势
            'left_hand_pose': poses_frame[75:120],   # (45,) 左手PCA - 修复ring finger！
            'right_hand_pose': poses_frame[120:165], # (45,) 右手PCA - 修复ring finger！
        }
        
        # SMPLX前向传播获取3D关节
        try:
            smplx_model = smplx_models[gender]
            joints_3d = smplx_forward(smplx_model, smplx_params, device)
            
            # 提取关节
            mo2cap2_joints = extract_mo2cap2_joints(joints_3d)
            
            # ⭐ 新方案：拆分为 body + left hand local + right hand local
            smplx_body_joints = extract_body_joints(joints_3d)                      # (25, 3) 身体，以pelvis为原点
            left_hand_local_joints = extract_left_hand_local_joints(joints_3d)     # (15, 3) 左手，以left_wrist为原点
            right_hand_local_joints = extract_right_hand_local_joints(joints_3d)   # (15, 3) 右手，以right_wrist为原点
            
            # 保留旧的wholebody（用于兼容性或对比）
            wholebody_joints = extract_wholebody_joints(joints_3d)                 # (55, 3) 全身，以pelvis为原点（已弃用）
            
        except Exception as e:
            print(f"\n❌ Error in SMPLX forward for {pair['3rd_path']}: {e}")
            skipped_count += 1
            continue
        
        # ========== 处理bbox（支持缓存复用和新检测） ==========
        img_path = os.path.join(third_img_dir, pair['3rd_path'])
        
        # 标记body bbox是否缺失
        body_bbox_missing = False
        
        # 判断bbox来源并处理
        if bbox_data is None:
            # ⚠️ 没有bbox数据（不应该发生，但做fallback）
            # 需要读取图片尺寸
            try:
                from PIL import Image
                with Image.open(img_path) as img_pil:
                    img_w, img_h = img_pil.size
            except Exception as e:
                print(f"\n❌ Error reading image size for {pair['3rd_path']}: {e}")
                skipped_count += 1
                continue
            
            bbox_raw = np.array([0, 0, img_w, img_h, 0.0], dtype=np.float32)
            bbox_failed_count += 1
            body_bbox_missing = True  # ⭐ 标记缺失
            bbox_processed = None
            bbox_quality = 0.0
        
        elif bbox_data.get('bbox_3rd') is not None:
            # ⭐ 情况1: 从缓存复用（已经处理过的bbox）
            # ✅ 性能优化：直接使用缓存数据，不读取图片！
            bbox_processed = bbox_data['bbox_3rd']
            bbox_raw = bbox_data.get('bbox_3rd_raw')
            bbox_quality = bbox_data.get('bbox_quality', 0.0)
            body_bbox_missing = bbox_data.get('bbox_3rd_missing', False)  # ⭐ 从缓存读取缺失标记
            
            # 如果缓存的bbox_raw不存在，从处理后的bbox反推一个（仅用于可视化）
            if bbox_raw is None:
                x, y, w, h = bbox_processed
                bbox_raw = np.array([x, y, x+w, y+h, 1.0], dtype=np.float32)
        
        else:
            # ⭐ 情况2: 新检测的bbox（需要处理）
            # 需要读取图片尺寸来处理bbox
            try:
                from PIL import Image
                with Image.open(img_path) as img_pil:
                    img_w, img_h = img_pil.size
            except Exception as e:
                print(f"\n❌ Error reading image size for {pair['3rd_path']}: {e}")
                skipped_count += 1
                continue
            
            bbox_raw = bbox_data.get('bbox_3rd_raw')
            
            if bbox_raw is None:
                # 检测失败，使用整图作为fallback
                bbox_raw = np.array([0, 0, img_w, img_h, 0.0], dtype=np.float32)
                bbox_failed_count += 1
                body_bbox_missing = True  # ⭐ 标记缺失
            
            # 转换格式 XYXY -> XYWH
            bbox_xywh = xyxy_to_xywh(bbox_raw)
            
            # SMPLer-X风格处理bbox
            bbox_processed = process_bbox(
                bbox_xywh,
                img_w, 
                img_h, 
                ratio=bbox_ratio, 
                aspect_ratio=192/256
            )
            
            if bbox_processed is None:
                # 如果处理后仍然无效，使用整图
                margin = 0.1
                bbox_processed = np.array([
                    img_w * margin,
                    img_h * margin,
                    img_w * (1 - 2 * margin),
                    img_h * (1 - 2 * margin)
                ], dtype=np.float32)
            
            # 评估bbox质量
            bbox_quality = assess_bbox_quality(bbox_processed, (img_h, img_w))
        
        bbox_quality_stats.append(bbox_quality)
        
        # 可视化（可选，只在需要时读取完整图片）
        if visualize and vis_output_dir and processed_count < 100:
            # ⚠️ 只有在可视化时才读取完整图片（避免性能损失）
            img = cv2.imread(img_path)
            if img is not None:
                vis_img = img.copy()
                
                # 画原始检测框（红色）
                x1, y1, x2, y2 = bbox_raw[:4].astype(int)
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(vis_img, f'Raw: {bbox_raw[4]:.2f}', 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                # 画处理后的框（绿色）
                x, y, w, h = bbox_processed.astype(int)
                cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(vis_img, f'Processed (Q={bbox_quality:.2f})', 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # 保存
                vis_path = os.path.join(vis_output_dir, f"bbox_{pair['3rd_path']}")
                cv2.imwrite(vis_path, vis_img)
        
        # 构建数据项
        data_item = {
            'pov_img_path': pair['pov_path'],
            '3rd_img_path': pair['3rd_path'],
            
            # ⭐ Body bbox (3rd view only)
            'bbox_3rd': bbox_processed.astype(np.float32),  # 处理后的bbox (XYWH)
            'bbox_3rd_raw': bbox_raw.astype(np.float32),    # 原始检测结果 (XYXY + score)
            'bbox_quality': float(bbox_quality),            # bbox质量分数
            'bbox_3rd_missing': body_bbox_missing,          # ⭐ body bbox缺失标记
            
            # ⭐ Hand bbox (POV view)
            'hand_bbox_pov_left': hand_pov['left_hand'].astype(np.float32) if hand_pov['left_hand'] is not None else None,
            'hand_bbox_pov_right': hand_pov['right_hand'].astype(np.float32) if hand_pov['right_hand'] is not None else None,
            'hand_bbox_pov_left_missing': hand_pov['left_hand_missing'],
            'hand_bbox_pov_right_missing': hand_pov['right_hand_missing'],
            
            # ⭐ Hand bbox (3rd view)
            'hand_bbox_3rd_left': hand_3rd['left_hand'].astype(np.float32) if hand_3rd['left_hand'] is not None else None,
            'hand_bbox_3rd_right': hand_3rd['right_hand'].astype(np.float32) if hand_3rd['right_hand'] is not None else None,
            'hand_bbox_3rd_left_missing': hand_3rd['left_hand_missing'],
            'hand_bbox_3rd_right_missing': hand_3rd['right_hand_missing'],
            
            'depth_path': None,
            'seg_path': None,
            'mo2cap2_local_joints': mo2cap2_joints.astype(np.float32),  # (15, 3) Mo2Cap2子集，以pelvis为原点
            
            # ⭐ 新方案：拆分的关节表示
            'smplx_body_joints': smplx_body_joints.astype(np.float32),                      # (25, 3) 身体关节，以pelvis为原点
            'left_hand_local_joints': left_hand_local_joints.astype(np.float32),           # (15, 3) 左手关节，以left_wrist为原点
            'right_hand_local_joints': right_hand_local_joints.astype(np.float32),         # (15, 3) 右手关节，以right_wrist为原点
            
            # 保留旧的wholebody（用于兼容性）
            'wholebody_local_joints': wholebody_joints.astype(np.float32),  # (55, 3) 全身，以pelvis为原点（已弃用）
            
            'smplx_params': smplx_params,
        }
        
        data_list.append(data_item)
        processed_count += 1
        
        # 定期保存checkpoint
        if checkpoint_path and (processed_count % save_interval == 0):
            checkpoint_data = {
                'data_list': data_list,
                'processed_count': processed_count,
                'total_count': len(paired_images),
                'timestamp': os.path.getmtime(__file__) if os.path.exists(__file__) else 0,
            }
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            # 不打印太多，避免刷屏
            if processed_count % (save_interval * 5) == 0:
                print(f"\n💾 Checkpoint saved at {processed_count} frames")
    
    # 统计信息
    print(f"\n✅ Processing complete!")
    print(f"   Processed: {processed_count} frames")
    print(f"   Skipped: {skipped_count} frames")
    print(f"   Bbox detection failed: {bbox_failed_count} frames (used full image)")
    
    if len(bbox_quality_stats) > 0:
        print(f"\n📊 Bbox质量统计:")
        print(f"   平均质量: {np.mean(bbox_quality_stats):.3f}")
        print(f"   最小质量: {np.min(bbox_quality_stats):.3f}")
        print(f"   最大质量: {np.max(bbox_quality_stats):.3f}")
        print(f"   中位数: {np.median(bbox_quality_stats):.3f}")
        
        # 质量分布
        high_quality = sum([1 for q in bbox_quality_stats if q >= 0.8])
        medium_quality = sum([1 for q in bbox_quality_stats if 0.5 <= q < 0.8])
        low_quality = sum([1 for q in bbox_quality_stats if q < 0.5])
        
        print(f"   高质量 (≥0.8): {high_quality} ({high_quality/len(bbox_quality_stats)*100:.1f}%)")
        print(f"   中等质量 (0.5-0.8): {medium_quality} ({medium_quality/len(bbox_quality_stats)*100:.1f}%)")
        print(f"   低质量 (<0.5): {low_quality} ({low_quality/len(bbox_quality_stats)*100:.1f}%)")
    
    return data_list


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Preprocess BEDLAM dual-view data with bbox')
    parser.add_argument('--pov_img_dir', type=str, required=True,
                        help='POV image directory')
    parser.add_argument('--third_img_dir', type=str, required=True,
                        help='3rd-person image directory')
    parser.add_argument('--smplx_dir', type=str, required=True,
                        help='SMPLX annotation directory (NPZ files)')
    parser.add_argument('--smplx_model_dir', type=str, required=True,
                        help='SMPLX model directory')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='Output PKL file path')
    parser.add_argument('--read_from_pkl', type=str, default=None,
                        help='⭐ Read from existing PKL to reuse bbox cache (incremental mode)')
    parser.add_argument('--csv_path', type=str, default=None,
                        help='⭐ CSV file path for Yaw rotation (e.g., be_seq_highbmi.csv)')
    parser.add_argument('--det_config', type=str, default=None,
                        help='MMDet detector config file')
    parser.add_argument('--det_checkpoint', type=str, default=None,
                        help='MMDet detector checkpoint file')
    parser.add_argument('--conf_thr', type=float, default=0.5,
                        help='Detection confidence threshold (default: 0.5)')
    parser.add_argument('--hand_conf_thr', type=float, default=0.5,
                        help='⭐ Hand detection confidence threshold (default: 0.5)')
    parser.add_argument('--enable_hand_bbox', action='store_true',
                        help='⭐ Enable hand bbox detection using Cascade R-CNN + ResNet-50 (OneHand10K)')
    parser.add_argument('--bbox_ratio', type=float, default=1.25,
                        help='Bbox expansion ratio (default: 1.25)')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU instead of GPU')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize bbox detection results (first 100 images)')
    parser.add_argument('--vis_output_dir', type=str, default='./bbox_visualizations',
                        help='Directory for bbox visualizations')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint if exists')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Checkpoint file path (default: auto-generated from output_pkl)')
    parser.add_argument('--save_interval', type=int, default=1000,
                        help='Save checkpoint every N frames (default: 1000)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for bbox detection (default: 1, use 8-16 for GPU acceleration)')
    parser.add_argument('--gpu_id', type=int, default=None,
                        help='Specific GPU ID to use (default: auto-select)')
    
    args = parser.parse_args()
    
    # 设置checkpoint路径
    if args.checkpoint_path is None:
        # 自动生成checkpoint文件名
        checkpoint_dir = os.path.join(os.path.dirname(args.output_pkl), 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_name = os.path.basename(args.output_pkl).replace('.pkl', '_checkpoint.pkl')
        args.checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    
    # 设置设备
    device = 'cpu' if args.cpu else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
        device = 'cpu'
    elif device == 'cuda' and args.gpu_id is not None:
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"   Using GPU: {args.gpu_id}")
    
    print("=" * 80)
    print("🚀 BEDLAM Dual-View数据预处理脚本（含Body + Hand Bbox）")
    print("=" * 80)
    print(f"   Device: {device}")
    print(f"   POV images: {args.pov_img_dir}")
    print(f"   3rd images: {args.third_img_dir}")
    print(f"   SMPLX annotations: {args.smplx_dir}")
    print(f"   SMPLX models: {args.smplx_model_dir}")
    print(f"   Body detection conf threshold: {args.conf_thr}")
    print(f"   Hand detection conf threshold: {args.hand_conf_thr}")
    print(f"   Hand bbox detection: {'✅ Enabled' if args.enable_hand_bbox else '❌ Disabled'}")
    print(f"   Bbox expansion ratio: {args.bbox_ratio}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Output: {args.output_pkl}")
    if args.read_from_pkl:
        print(f"   ⭐ Incremental mode: reading from {args.read_from_pkl}")
    if args.resume:
        print(f"   Resume: True")
        print(f"   Checkpoint: {args.checkpoint_path}")
    
    # ⭐ 步骤0: 加载已有bbox缓存（如果指定）
    existing_bbox_map = {}
    if args.read_from_pkl:
        existing_bbox_map = load_existing_bbox_map(args.read_from_pkl)
    
    # ⭐ 步骤0.5: 解析CSV获取Yaw旋转（如果指定）
    yaw_map = {}
    if args.csv_path:
        yaw_map = parse_yaw_from_csv(args.csv_path)
        if yaw_map:
            print(f"   ✅ 成功加载 {len(yaw_map)} 个sequence的Yaw数据")
        else:
            print(f"   ⚠️  Warning: 未能从CSV加载Yaw数据，将使用NPZ原始global_orient")
    
    # 步骤1: 扫描图片配对
    paired_images = scan_image_pairs(args.pov_img_dir, args.third_img_dir)
    
    # 步骤2: 加载SMPLX标注
    seq_data_dict = load_smplx_annotations(args.smplx_dir, paired_images)
    
    # 步骤3: 加载SMPLX模型
    print("\n" + "=" * 80)
    print("📦 加载SMPLX模型")
    print("=" * 80)
    
    smplx_models = {}
    for gender in ['male', 'female']:
        print(f"   Loading {gender} model...")
        smplx_models[gender] = load_smplx_model(args.smplx_model_dir, gender, device)
    print("✅ SMPLX models loaded (male, female)")
    
    # ⭐ 步骤3.5: 检查是否需要初始化检测器
    # 如果所有图片的bbox都已缓存，则跳过detector初始化（节省时间）
    need_detector = False
    if existing_bbox_map:
        # 检查有多少图片需要新检测
        missing_count = 0
        for pair in paired_images:
            if pair['3rd_path'] not in existing_bbox_map:
                missing_count += 1
        
        if missing_count > 0:
            need_detector = True
            print(f"\n💡 发现 {missing_count} 张图片需要检测bbox，将初始化检测器")
        else:
            print(f"\n✨ 所有图片的bbox均已缓存，跳过检测器初始化（节省时间）")
    else:
        # 没有缓存，需要检测所有图片
        need_detector = True
    
    # 步骤4: 初始化MMDetection检测器（如果需要）
    detector = None
    detector_config = None
    
    if need_detector:
        print("\n" + "=" * 80)
        print("📦 初始化MMDetection检测器（Body Bbox）")
        print("=" * 80)
        
        detector, detector_config = init_mmdet_detector(args.det_config, args.det_checkpoint, device)
        print("✅ Body detector initialized")
    else:
        print("\n" + "=" * 80)
        print("⏭️  跳过Body检测器初始化（不需要检测新bbox）")
        print("=" * 80)
    
    # ⭐ 步骤4.5: 初始化手部检测器（如果启用）
    hand_detector = None
    
    if args.enable_hand_bbox:
        print("\n" + "=" * 80)
        print("📦 初始化手部检测器（Hand Bbox - Cascade R-CNN + ResNet-50）")
        print("=" * 80)
        
        det_model, pose_model = init_hand_detector(device)
        
        if det_model is not None and pose_model is not None:
            hand_detector = (det_model, pose_model)
            print("✅ Hand detector initialized (Cascade R-CNN + ResNet-50)")
        else:
            print("⚠️  Hand detector initialization failed, will proceed without hand bbox")
    else:
        print("\n" + "=" * 80)
        print("⏭️  手部bbox检测未启用（使用 --enable_hand_bbox 启用）")
        print("=" * 80)
    
    # 步骤5: 处理数据（含bbox检测）
    data_list = process_dual_view_data_with_bbox(
        paired_images=paired_images,
        seq_data_dict=seq_data_dict,
        smplx_models=smplx_models,
        detector=detector,
        third_img_dir=args.third_img_dir,
        pov_img_dir=args.pov_img_dir,  # ⭐ 新增
        hand_detector=hand_detector,  # ⭐ 新增
        device=device,
        conf_thr=args.conf_thr,
        hand_conf_thr=args.hand_conf_thr,  # ⭐ 新增
        bbox_ratio=args.bbox_ratio,
        visualize=args.visualize,
        vis_output_dir=args.vis_output_dir if args.visualize else None,
        checkpoint_path=args.checkpoint_path if args.resume else None,
        save_interval=args.save_interval,
        batch_size=args.batch_size,
        detector_config=detector_config,
        existing_bbox_map=existing_bbox_map,  # ⭐ 传入bbox缓存
        yaw_map=yaw_map  # ⭐ 传入Yaw旋转映射
    )
    
    # 步骤6: 保存PKL
    print("\n" + "=" * 80)
    print("💾 保存PKL文件")
    print("=" * 80)
    
    output_data = {'data_list': data_list}
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_pkl), exist_ok=True)
    
    with open(args.output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"✅ Saved to: {args.output_pkl}")
    
    # 清理checkpoint文件（如果使用了resume）
    if args.resume and os.path.exists(args.checkpoint_path):
        try:
            os.remove(args.checkpoint_path)
            print(f"🗑️  Cleaned up checkpoint: {args.checkpoint_path}")
        except Exception as e:
            print(f"⚠️  Failed to remove checkpoint: {e}")
    
    # 统计信息
    print("\n" + "=" * 80)
    print("📊 数据集统计")
    print("=" * 80)
    print(f"   Total frames: {len(data_list)}")
    print(f"   File size: {os.path.getsize(args.output_pkl) / 1024 / 1024:.2f} MB")
    
    # 显示样本
    if len(data_list) > 0:
        sample = data_list[0]
        print(f"\n📋 Sample data item:")
        print(f"   POV image: {sample['pov_img_path']}")
        print(f"   3rd image: {sample['3rd_img_path']}")
        print(f"   Bbox (processed): {sample['bbox_3rd']}")
        print(f"   Bbox (raw): {sample['bbox_3rd_raw']}")
        print(f"   Bbox quality: {sample['bbox_quality']:.3f}")
        print(f"   Mo2Cap2 joints shape: {sample['mo2cap2_local_joints'].shape}")
        print(f"   SMPLX body joints shape: {sample['smplx_body_joints'].shape}")
        print(f"   Left hand local joints shape: {sample['left_hand_local_joints'].shape}")
        print(f"   Right hand local joints shape: {sample['right_hand_local_joints'].shape}")
        print(f"   Wholebody joints shape (deprecated): {sample['wholebody_local_joints'].shape}")
        print(f"   SMPLX params: {list(sample['smplx_params'].keys())}")
    
    print("\n" + "=" * 80)
    print("✅ Done!")
    print("=" * 80)


if __name__ == '__main__':
    main()
