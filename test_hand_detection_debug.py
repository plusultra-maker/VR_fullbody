#!/usr/bin/env python3
"""
详细测试手部检测（带调试信息）

用法:
    python test_hand_detection_debug.py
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
print("🧪 详细测试手部检测器（Cascade R-CNN + ResNet-50）")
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
print("✅ 检测器初始化成功")

# 测试图片路径
test_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
test_images = []

if os.path.exists(test_img_dir):
    # 获取前3张图片进行测试
    all_imgs = sorted([f for f in os.listdir(test_img_dir) if f.endswith('.png')])
    test_images = [os.path.join(test_img_dir, img) for img in all_imgs[:3]]

if len(test_images) == 0:
    print("⚠️  未找到测试图片")
    sys.exit(1)

print(f"\n🖼️  测试 {len(test_images)} 张图片（详细模式）...")

# 创建输出目录
output_dir = "output/hand_bbox_debug"
os.makedirs(output_dir, exist_ok=True)

# 手动测试不同置信度阈值
conf_thresholds = [0.3, 0.4, 0.5]

for img_path in test_images[:1]:  # 只测试第一张图片
    print(f"\n{'='*80}")
    print(f"处理: {os.path.basename(img_path)}")
    print(f"{'='*80}")
    
    img = cv2.imread(img_path)
    if img is None:
        print("❌ 无法读取图片")
        continue
    
    print(f"图片尺寸: {img.shape}")
    
    # 第一步：检测
    from mmdet.apis import inference_detector
    
    print("\n🔍 步骤1: Cascade R-CNN检测...")
    det_results = inference_detector(det_model, img)
    
    # 处理结果
    if hasattr(det_results, 'pred_instances'):
        hand_bboxes = det_results.pred_instances.bboxes.cpu().numpy()
        hand_scores = det_results.pred_instances.scores.cpu().numpy()
    else:
        # MMDet 2.x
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
    
    print(f"✅ 检测到 {len(hand_bboxes)} 个候选bbox")
    
    if len(hand_bboxes) > 0:
        print(f"\n所有候选bbox（按置信度排序）:")
        sorted_indices = np.argsort(hand_scores)[::-1]
        for idx in sorted_indices[:10]:  # 只显示前10个
            bbox = hand_bboxes[idx]
            score = hand_scores[idx]
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            print(f"  [{idx}] score={score:.3f}, bbox=[{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}], size={w:.0f}x{h:.0f}")
    
    # 测试不同阈值
    for conf_thr in conf_thresholds:
        print(f"\n📊 测试置信度阈值 = {conf_thr}")
        
        valid_indices = hand_scores > conf_thr
        filtered_bboxes = hand_bboxes[valid_indices]
        filtered_scores = hand_scores[valid_indices]
        
        print(f"   过滤后: {len(filtered_bboxes)} 个bbox")
        
        # 可视化
        if len(filtered_bboxes) > 0:
            img_vis = img.copy()
            
            for i, bbox in enumerate(filtered_bboxes):
                score = filtered_scores[i]
                x1, y1, x2, y2 = bbox.astype(int)
                
                # 根据位置判断左右手
                center_x = (x1 + x2) / 2
                color = (0, 255, 0) if center_x < img.shape[1] / 2 else (255, 0, 0)
                label = "Left" if center_x < img.shape[1] / 2 else "Right"
                
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 3)
                cv2.putText(img_vis, f'{label}: {score:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # 保存
            output_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(img_path))[0]}_thr{conf_thr:.1f}.png")
            cv2.imwrite(output_path, img_vis)
            print(f"   ✅ 保存: {output_path}")

print("\n" + "=" * 80)
print(f"✅ 测试完成！可视化结果保存在: {output_dir}")
print("=" * 80)
