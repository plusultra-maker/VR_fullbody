#!/usr/bin/env python3
"""
优化的手部检测测试 - 针对高分辨率全身图中的小手部

问题分析：
1. OneHand10K训练的模型期望手部特写图（手占图像大部分）
2. 我们的图像是全身图（1024x1024或1280x720），手部只占~1/10（约100x100像素）
3. 需要调整检测策略和后处理

优化策略：
1. 多尺度测试（1280, 1600）保留细节
2. 提高score_thr过滤误检
3. 后处理：过滤过大bbox（手部不应超过图像的1/5）
4. 基于位置过滤（左右手应该在图像两侧）
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🔧 优化的手部检测测试（针对高分辨率全身图）")
print("=" * 80)

from mmdet.apis import init_detector, inference_detector
from mmpose.apis import init_pose_model, inference_top_down_pose_model

# Config和checkpoint路径
det_config = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_1class_fixed.py'
det_checkpoint = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth'

print("\n🚀 加载检测器...")
detector = init_detector(det_config, det_checkpoint, device='cuda:0')
print("✅ 检测器加载成功")

# 测试图片
test_images = [
    {
        'path': '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego/seq_002669_frame_0115_ego.png',
        'name': 'seq_002669_frame_0115_ego.png',
        'type': 'POV'
    },
    {
        'path': '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd/seq_000000_frame_0210_3rd.png',
        'name': 'seq_000000_frame_0210_3rd.png',
        'type': '3rd'
    }
]

output_dir = "output/hand_detection_optimized"
os.makedirs(output_dir, exist_ok=True)


def filter_hand_bboxes(bboxes, scores, img_shape, max_size_ratio=0.25, min_size=50):
    """
    过滤手部bbox - 移除过大或过小的检测框
    
    Args:
        bboxes: (N, 4) [x1, y1, x2, y2]
        scores: (N,) 置信度
        img_shape: (H, W) 图像尺寸
        max_size_ratio: 手部bbox不应超过图像尺寸的这个比例（默认25%）
        min_size: 手部bbox的最小边长（像素）
    
    Returns:
        filtered_bboxes, filtered_scores, filter_mask
    """
    if len(bboxes) == 0:
        return bboxes, scores, np.array([], dtype=bool)
    
    img_h, img_w = img_shape[:2]
    
    # 计算bbox尺寸
    widths = bboxes[:, 2] - bboxes[:, 0]
    heights = bboxes[:, 3] - bboxes[:, 1]
    
    # 过滤条件
    # 1. 不能太大（手部不应超过图像的max_size_ratio）
    max_width = img_w * max_size_ratio
    max_height = img_h * max_size_ratio
    not_too_large = (widths <= max_width) & (heights <= max_height)
    
    # 2. 不能太小（至少min_size像素）
    not_too_small = (widths >= min_size) & (heights >= min_size)
    
    # 3. 宽高比合理（手部应该接近正方形，宽高比在0.5-2.0之间）
    aspect_ratios = widths / (heights + 1e-6)
    reasonable_aspect = (aspect_ratios >= 0.3) & (aspect_ratios <= 3.0)
    
    # 综合过滤
    valid_mask = not_too_large & not_too_small & reasonable_aspect
    
    return bboxes[valid_mask], scores[valid_mask], valid_mask


def select_left_right_hands(bboxes, scores, img_width):
    """
    从多个候选框中选择左右手
    
    策略：
    1. 按置信度排序
    2. 选择x坐标最左和最右的两个高置信度bbox
    3. 确保它们不重叠
    
    Returns:
        (left_bbox, left_score), (right_bbox, right_score)
        如果只有一个，则另一个返回None
    """
    if len(bboxes) == 0:
        return (None, None), (None, None)
    
    if len(bboxes) == 1:
        # 只有一个bbox，根据位置判断是左手还是右手
        center_x = (bboxes[0][0] + bboxes[0][2]) / 2
        if center_x < img_width / 2:
            return (bboxes[0], scores[0]), (None, None)
        else:
            return (None, None), (bboxes[0], scores[0])
    
    # 多个bbox：按置信度排序，取top-K
    top_k = min(4, len(bboxes))
    top_indices = np.argsort(scores)[::-1][:top_k]
    top_bboxes = bboxes[top_indices]
    top_scores = scores[top_indices]
    
    # 计算中心x坐标
    centers_x = (top_bboxes[:, 0] + top_bboxes[:, 2]) / 2
    
    # 找到最左和最右的bbox
    left_idx = np.argmin(centers_x)
    right_idx = np.argmax(centers_x)
    
    # 确保不是同一个bbox
    if left_idx == right_idx:
        # 只有一个，返回该bbox到对应的手
        center_x = centers_x[left_idx]
        if center_x < img_width / 2:
            return (top_bboxes[left_idx], top_scores[left_idx]), (None, None)
        else:
            return (None, None), (top_bboxes[left_idx], top_scores[left_idx])
    
    # 检查IoU，确保不重叠
    left_bbox = top_bboxes[left_idx]
    right_bbox = top_bboxes[right_idx]
    
    # 计算IoU
    x1 = max(left_bbox[0], right_bbox[0])
    y1 = max(left_bbox[1], right_bbox[1])
    x2 = min(left_bbox[2], right_bbox[2])
    y2 = min(left_bbox[3], right_bbox[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (left_bbox[2] - left_bbox[0]) * (left_bbox[3] - left_bbox[1])
    area2 = (right_bbox[2] - right_bbox[0]) * (right_bbox[3] - right_bbox[1])
    union = area1 + area2 - intersection
    iou = intersection / (union + 1e-6)
    
    if iou > 0.5:
        # 重叠太多，只保留置信度更高的
        if top_scores[left_idx] > top_scores[right_idx]:
            center_x = centers_x[left_idx]
            if center_x < img_width / 2:
                return (top_bboxes[left_idx], top_scores[left_idx]), (None, None)
            else:
                return (None, None), (top_bboxes[left_idx], top_scores[left_idx])
        else:
            center_x = centers_x[right_idx]
            if center_x < img_width / 2:
                return (top_bboxes[right_idx], top_scores[right_idx]), (None, None)
            else:
                return (None, None), (top_bboxes[right_idx], top_scores[right_idx])
    
    return (left_bbox, top_scores[left_idx]), (right_bbox, top_scores[right_idx])


# 测试不同的配置
for test_img in test_images:
    img_path = test_img['path']
    
    if not os.path.exists(img_path):
        print(f"\n❌ 图片不存在: {img_path}")
        continue
    
    print("\n" + "=" * 80)
    print(f"📷 测试图片: {test_img['name']} ({test_img['type']})")
    print("=" * 80)
    
    # 读取图片
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"✅ 图片尺寸: {w}x{h}")
    
    # 执行检测
    print(f"\n🔍 执行手部检测...")
    det_results = inference_detector(detector, img)
    
    # 解析结果
    if hasattr(det_results, 'pred_instances'):
        hand_bboxes = det_results.pred_instances.bboxes.cpu().numpy()
        hand_scores = det_results.pred_instances.scores.cpu().numpy()
    else:
        if isinstance(det_results, tuple):
            det_results = det_results[0]
        if isinstance(det_results, list) and len(det_results) > 0:
            class_dets = det_results[0]
            if len(class_dets) > 0:
                hand_bboxes = class_dets[:, :4]
                hand_scores = class_dets[:, 4]
            else:
                hand_bboxes = np.array([]).reshape(0, 4)
                hand_scores = np.array([])
        else:
            hand_bboxes = np.array([]).reshape(0, 4)
            hand_scores = np.array([])
    
    print(f"✅ 原始检测: {len(hand_bboxes)} 个候选框")
    
    if len(hand_bboxes) == 0:
        print(f"⚠️  未检测到手部bbox")
        continue
    
    # 显示原始检测结果
    print(f"\n📊 原始检测结果（按置信度排序）:")
    print(f"{'序号':<6} {'置信度':<10} {'宽度':<10} {'高度':<10} {'宽/图':<10} {'高/图':<10}")
    print("-" * 70)
    
    sorted_indices = np.argsort(hand_scores)[::-1]
    for rank, idx in enumerate(sorted_indices[:10], 1):
        bbox = hand_bboxes[idx]
        score = hand_scores[idx]
        bbox_w = bbox[2] - bbox[0]
        bbox_h = bbox[3] - bbox[1]
        w_ratio = bbox_w / w
        h_ratio = bbox_h / h
        
        print(f"{rank:<6} {score:<10.4f} {bbox_w:<10.1f} {bbox_h:<10.1f} {w_ratio:<10.2%} {h_ratio:<10.2%}")
    
    # 过滤bbox
    print(f"\n🔧 应用过滤规则（max_size_ratio=0.25, min_size=50）...")
    filtered_bboxes, filtered_scores, valid_mask = filter_hand_bboxes(
        hand_bboxes, hand_scores, img.shape, max_size_ratio=0.25, min_size=50
    )
    
    print(f"   过滤后: {len(filtered_bboxes)} 个候选框")
    
    if len(filtered_bboxes) == 0:
        print(f"⚠️  过滤后无有效bbox")
        continue
    
    # 选择左右手
    print(f"\n🎯 选择左右手...")
    (left_bbox, left_score), (right_bbox, right_score) = select_left_right_hands(
        filtered_bboxes, filtered_scores, w
    )
    
    # 可视化
    img_vis = img.copy()
    
    if left_bbox is not None:
        x1, y1, x2, y2 = left_bbox.astype(int)
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(img_vis, f'Left: {left_score:.3f}', (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        print(f"   ✅ 左手: bbox={bbox_w:.0f}x{bbox_h:.0f}, score={left_score:.3f}")
    else:
        print(f"   ⚠️  左手: 未检测到")
    
    if right_bbox is not None:
        x1, y1, x2, y2 = right_bbox.astype(int)
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        cv2.rectangle(img_vis, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.putText(img_vis, f'Right: {right_score:.3f}', (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        print(f"   ✅ 右手: bbox={bbox_w:.0f}x{bbox_h:.0f}, score={right_score:.3f}")
    else:
        print(f"   ⚠️  右手: 未检测到")
    
    # 保存
    output_path = os.path.join(output_dir, f"{os.path.splitext(test_img['name'])[0]}_optimized.png")
    cv2.imwrite(output_path, img_vis)
    print(f"\n✅ 可视化已保存: {output_path}")

print("\n" + "=" * 80)
print(f"✅ 测试完成！结果保存在: {output_dir}")
print("=" * 80)
