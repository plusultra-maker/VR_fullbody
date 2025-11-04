#!/usr/bin/env python3
"""
BEDLAM Dual-View数据预处理脚本（含Bbox预计算）

功能：
1. 扫描POV和3rd两个图片文件夹
2. 验证图片配对关系 (每个POV图片必须有对应的3rd图片)
3. 加载SMPLX NPZ标注
4. 使用SMPLX模型前向传播获取3D关节
5. 使用MMDetection预计算3rd view图片的bbox
6. 对bbox进行SMPLer-X风格处理（sanitize + aspect ratio + padding）
7. 生成包含双视角路径和bbox的PKL文件

新增功能：
- 使用Faster R-CNN检测3rd view图片中的人物bbox
- 应用SMPLer-X的bbox处理流程
- 支持bbox质量评估和可视化
- 自动处理检测失败的情况

输出PKL格式：
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            'bbox_3rd': [x, y, w, h],  # 处理后的bbox (XYWH格式)
            'bbox_3rd_raw': [x1, y1, x2, y2, score],  # 原始检测结果 (XYXY格式)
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
# MMDetection检测器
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
        flat_hand_mean=False,
        use_hands=True,
        use_face=True,
    ).to(device)
    
    return model


def smplx_forward(smplx_model, smplx_params, device='cuda'):
    """
    SMPLX前向传播，获取3D关节位置
    
    ⭐⭐⭐ 重要修改：强制 global_orient=0 以对齐训练时的FK ⭐⭐⭐
    
    原因：
    - 训练时模型不预测 global_orient（只预测 body_pose, betas, hand_pose）
    - 训练中FK使用 global_orient=0
    - 因此preprocessing也必须使用 global_orient=0 来计算GT 3D joints
    - 这样GT和预测的3D joints才在同一个局部坐标系（以pelvis为原点，无全局旋转）
    
    Args:
        smplx_model: SMPLX模型
        smplx_params: dict包含 body_pose, betas, global_orient, transl, hand_pose等
        device: 'cuda' or 'cpu'
    
    Returns:
        joints_3d: (127, 3) numpy array, SMPLX 3D关节位置（局部坐标系）
    """
    # 转换为tensor并移到设备
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(device)
        return x
    
    # ⭐⭐⭐ 强制 global_orient=0，与训练时FK对齐 ⭐⭐⭐
    global_orient_zero = torch.zeros(1, 3, device=device)
    
    # SMPLX前向
    output = smplx_model(
        body_pose=to_tensor(smplx_params['body_pose']).reshape(1, -1),
        betas=to_tensor(smplx_params['betas']).unsqueeze(0),
        global_orient=global_orient_zero,  # ⭐ 强制为0（不使用原始值）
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
# 主处理流程
# ============================================================================

def process_dual_view_data_with_bbox(
    paired_images, 
    seq_data_dict, 
    smplx_models, 
    detector,
    third_img_dir,
    device='cuda',
    conf_thr=0.5,
    bbox_ratio=1.25,
    visualize=False,
    vis_output_dir=None,
    checkpoint_path=None,
    save_interval=1000,
    batch_size=8,
    detector_config=None
):
    """
    处理双视角数据，生成训练用的PKL格式（包含bbox）
    
    Args:
        paired_images: 配对的图片列表
        seq_data_dict: 序列SMPLX数据
        smplx_models: SMPLX模型字典 {'male': model, 'female': model}
        detector: MMDet检测器
        third_img_dir: 3rd view图片目录
        device: 'cuda' or 'cpu'
        conf_thr: 检测置信度阈值
        bbox_ratio: bbox扩展比例
        visualize: 是否可视化bbox
        vis_output_dir: 可视化输出目录
        checkpoint_path: checkpoint文件路径（用于断点续传）
        save_interval: 自动保存间隔（帧数）
        batch_size: bbox检测批量大小（GPU加速）
        detector_config: mmdet config 对象（用于 mmdet 2.x 兼容性）
    
    Returns:
        data_list: list of dict
    """
    print("\n" + "=" * 80)
    print("🔄 处理双视角数据（含Bbox预计算）")
    print("=" * 80)
    print(f"   Batch size: {batch_size} (GPU加速)")
    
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
    
    # 预先进行批量bbox检测（GPU加速）
    print("\n" + "=" * 80)
    print("🔍 批量检测3rd view bbox (GPU加速)")
    print("=" * 80)
    
    third_img_paths = [os.path.join(third_img_dir, pair['3rd_path']) for pair in remaining_images]
    
    # 分批进行检测
    all_bboxes = []
    for batch_start in tqdm(range(0, len(third_img_paths), batch_size), desc="Detecting bboxes"):
        batch_end = min(batch_start + batch_size, len(third_img_paths))
        batch_paths = third_img_paths[batch_start:batch_end]
        
        batch_bboxes = detect_person_bbox_batch(detector, batch_paths, conf_thr=conf_thr, device=device, detector_config=detector_config)
        all_bboxes.extend(batch_bboxes)
    
    print(f"✅ Batch detection complete: {len(all_bboxes)} frames processed")
    
    # 现在逐帧处理数据和关节
    for idx, (pair, bbox_raw) in enumerate(tqdm(zip(remaining_images, all_bboxes), desc="Processing frames", initial=start_idx, total=len(paired_images))):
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
        
        smplx_params = {
            'body_pose': poses_frame[3:66],          # (63,) 身体姿势
            'betas': seq_data['betas'].astype(np.float32),
            'global_orient': seq_data['global_ori'][frame_id].astype(np.float32),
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
        
        # ========== 使用预检测的bbox ==========
        if bbox_raw is None:
            # 检测失败，使用整图作为fallback
            img = cv2.imread(os.path.join(third_img_dir, pair['3rd_path']))
            if img is None:
                skipped_count += 1
                continue
            
            img_h, img_w = img.shape[:2]
            bbox_raw = np.array([0, 0, img_w, img_h, 0.0], dtype=np.float32)
            bbox_failed_count += 1
        else:
            img = cv2.imread(os.path.join(third_img_dir, pair['3rd_path']))
            if img is None:
                skipped_count += 1
                continue
            img_h, img_w = img.shape[:2]
        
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
        
        # 可视化（可选）
        if visualize and vis_output_dir and processed_count < 100:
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
            'bbox_3rd': bbox_processed.astype(np.float32),  # 处理后的bbox (XYWH)
            'bbox_3rd_raw': bbox_raw.astype(np.float32),    # 原始检测结果 (XYXY + score)
            'bbox_quality': float(bbox_quality),            # bbox质量分数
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
    parser.add_argument('--det_config', type=str, default=None,
                        help='MMDet detector config file')
    parser.add_argument('--det_checkpoint', type=str, default=None,
                        help='MMDet detector checkpoint file')
    parser.add_argument('--conf_thr', type=float, default=0.5,
                        help='Detection confidence threshold (default: 0.5)')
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
    print("🚀 BEDLAM Dual-View数据预处理脚本（含Bbox）")
    print("=" * 80)
    print(f"   Device: {device}")
    print(f"   POV images: {args.pov_img_dir}")
    print(f"   3rd images: {args.third_img_dir}")
    print(f"   SMPLX annotations: {args.smplx_dir}")
    print(f"   SMPLX models: {args.smplx_model_dir}")
    print(f"   Detection conf threshold: {args.conf_thr}")
    print(f"   Bbox expansion ratio: {args.bbox_ratio}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Output: {args.output_pkl}")
    if args.resume:
        print(f"   Resume: True")
        print(f"   Checkpoint: {args.checkpoint_path}")
    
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
    
    # 步骤4: 初始化MMDetection检测器
    print("\n" + "=" * 80)
    print("📦 初始化MMDetection检测器")
    print("=" * 80)
    
    detector, detector_config = init_mmdet_detector(args.det_config, args.det_checkpoint, device)
    print("✅ Detector initialized")
    
    # 步骤5: 处理数据（含bbox检测）
    data_list = process_dual_view_data_with_bbox(
        paired_images=paired_images,
        seq_data_dict=seq_data_dict,
        smplx_models=smplx_models,
        detector=detector,
        third_img_dir=args.third_img_dir,
        device=device,
        conf_thr=args.conf_thr,
        bbox_ratio=args.bbox_ratio,
        visualize=args.visualize,
        vis_output_dir=args.vis_output_dir if args.visualize else None,
        checkpoint_path=args.checkpoint_path if args.resume else None,
        save_interval=args.save_interval,
        batch_size=args.batch_size,
        detector_config=detector_config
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
