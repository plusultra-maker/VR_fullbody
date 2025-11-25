#!/usr/bin/env python3
"""
测试特定图片的手部检测

测试图片：
1. seq_002669_frame_0115_ego.png (POV视角)
2. seq_000000_frame_0210_3rd.png (3rd视角)

用法:
    python test_specific_images.py
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🧪 测试特定图片的手部检测（Cascade R-CNN + ResNet-50）")
print("=" * 80)

# 导入检测函数
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_body_hand_model import (
    init_hand_detector
)

# 初始化检测器
print("\n📦 初始化手部检测器...")
detector_tuple = init_hand_detector(device='cuda')

if detector_tuple is None or detector_tuple[0] is None:
    print("❌ 检测器初始化失败")
    sys.exit(1)

det_model, pose_model = detector_tuple
print("✅ 检测器初始化成功\n")

# 测试图片路径
test_images = [
    {
        'path': '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego/seq_002669_frame_0115_ego.png',
        'name': 'seq_002669_frame_0115_ego.png (POV视角)',
        'type': 'POV'
    },
    {
        'path': '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd/seq_000000_frame_0210_3rd.png',
        'name': 'seq_000000_frame_0210_3rd.png (3rd视角)',
        'type': '3rd'
    }
]

# 创建输出目录
output_dir = "output/hand_bbox_specific_test"
os.makedirs(output_dir, exist_ok=True)

from mmdet.apis import inference_detector

# 测试不同置信度阈值
conf_thresholds = [0.1, 0.3, 0.5, 0.7]

for test_img in test_images:
    img_path = test_img['path']
    
    if not os.path.exists(img_path):
        print(f"❌ 图片不存在: {img_path}\n")
        continue
    
    print("=" * 80)
    print(f"📷 测试图片: {test_img['name']}")
    print("=" * 80)
    
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ 无法读取图片: {img_path}\n")
        continue
    
    print(f"✅ 图片尺寸: {img.shape[1]}x{img.shape[0]} (WxH)")
    
    # 检测
    print(f"\n🔍 执行Cascade R-CNN检测...")
    det_results = inference_detector(det_model, img)
    
    # 处理结果
    if hasattr(det_results, 'pred_instances'):
        # MMDet 3.x
        hand_bboxes = det_results.pred_instances.bboxes.cpu().numpy()
        hand_scores = det_results.pred_instances.scores.cpu().numpy()
        print(f"   (使用MMDet 3.x API)")
    else:
        # MMDet 2.x
        print(f"   (使用MMDet 2.x API)")
        if isinstance(det_results, list) and len(det_results) > 0:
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
    
    print(f"✅ 原始检测结果: {len(hand_bboxes)} 个候选bbox\n")
    
    if len(hand_bboxes) > 0:
        # 显示所有候选bbox（按置信度排序）
        print(f"所有候选bbox（按置信度从高到低）:")
        print(f"{'序号':<6} {'置信度':<10} {'X1':<8} {'Y1':<8} {'X2':<8} {'Y2':<8} {'宽度':<8} {'高度':<8} {'中心X':<8}")
        print("-" * 90)
        
        sorted_indices = np.argsort(hand_scores)[::-1]
        for rank, idx in enumerate(sorted_indices[:20], 1):  # 显示前20个
            bbox = hand_bboxes[idx]
            score = hand_scores[idx]
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1
            center_x = (x1 + x2) / 2
            
            print(f"{rank:<6} {score:<10.4f} {x1:<8.1f} {y1:<8.1f} {x2:<8.1f} {y2:<8.1f} {w:<8.1f} {h:<8.1f} {center_x:<8.1f}")
        
        print()
        
        # 为每个阈值创建可视化
        for conf_thr in conf_thresholds:
            valid_indices = hand_scores > conf_thr
            filtered_bboxes = hand_bboxes[valid_indices]
            filtered_scores = hand_scores[valid_indices]
            
            print(f"📊 置信度阈值 {conf_thr}: {len(filtered_bboxes)} 个bbox通过")
            
            if len(filtered_bboxes) > 0:
                img_vis = img.copy()
                
                # 对通过阈值的bbox进行左右手分类
                if len(filtered_bboxes) >= 2:
                    # 按x坐标排序，取前2个
                    centers_x = [(bbox[0] + bbox[2]) / 2 for bbox in filtered_bboxes]
                    sorted_by_x = sorted(enumerate(centers_x), key=lambda x: x[1])
                    
                    left_idx = sorted_by_x[0][0]
                    right_idx = sorted_by_x[1][0]
                    
                    # 画左手（绿色）
                    bbox = filtered_bboxes[left_idx]
                    score = filtered_scores[left_idx]
                    x1, y1, x2, y2 = bbox.astype(int)
                    cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 4)
                    cv2.putText(img_vis, f'Left: {score:.3f}', (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    
                    # 画右手（蓝色）
                    bbox = filtered_bboxes[right_idx]
                    score = filtered_scores[right_idx]
                    x1, y1, x2, y2 = bbox.astype(int)
                    cv2.rectangle(img_vis, (x1, y1), (x2, y2), (255, 0, 0), 4)
                    cv2.putText(img_vis, f'Right: {score:.3f}', (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 3)
                    
                    print(f"   左手: x1={filtered_bboxes[left_idx][0]:.1f}, score={filtered_scores[left_idx]:.3f}")
                    print(f"   右手: x1={filtered_bboxes[right_idx][0]:.1f}, score={filtered_scores[right_idx]:.3f}")
                    
                elif len(filtered_bboxes) == 1:
                    # 只有一个bbox
                    bbox = filtered_bboxes[0]
                    score = filtered_scores[0]
                    x1, y1, x2, y2 = bbox.astype(int)
                    center_x = (x1 + x2) / 2
                    
                    # 根据位置判断
                    is_left = center_x < img.shape[1] / 2
                    color = (0, 255, 0) if is_left else (255, 0, 0)
                    label = 'Left' if is_left else 'Right'
                    
                    cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 4)
                    cv2.putText(img_vis, f'{label}: {score:.3f}', (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                    
                    print(f"   {label}手: x1={x1:.1f}, score={score:.3f}")
                
                # 保存可视化
                basename = os.path.splitext(os.path.basename(img_path))[0]
                output_path = os.path.join(output_dir, f"{basename}_thr{conf_thr:.1f}.png")
                cv2.imwrite(output_path, img_vis)
                print(f"   ✅ 保存: {output_path}")
            
            print()
    else:
        print("⚠️  未检测到任何手部bbox")
        
        # 保存原图
        basename = os.path.splitext(os.path.basename(img_path))[0]
        output_path = os.path.join(output_dir, f"{basename}_no_detection.png")
        cv2.imwrite(output_path, img)
        print(f"   ✅ 保存原图: {output_path}")
    
    print()

print("=" * 80)
print(f"✅ 测试完成！可视化结果保存在: {output_dir}")
print("=" * 80)
