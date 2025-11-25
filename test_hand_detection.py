#!/usr/bin/env python3
"""
测试Cascade R-CNN + HRNet手部检测功能

用法:
    python test_hand_detection.py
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
print("🧪 测试手部检测器（Cascade R-CNN + HRNet）")
print("=" * 80)

# 导入检测函数
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_body_hand_model import (
    init_hand_detector,
    detect_hand_bboxes
)

# 初始化检测器
print("\n📦 初始化手部检测器...")
detector_tuple = init_hand_detector(device='cuda')

if detector_tuple is None or detector_tuple[0] is None:
    print("❌ 检测器初始化失败")
    sys.exit(1)

print("✅ 检测器初始化成功")

# 测试图片路径
test_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
test_images = []

if os.path.exists(test_img_dir):
    # 获取前5张图片进行测试
    all_imgs = sorted([f for f in os.listdir(test_img_dir) if f.endswith('.png')])
    test_images = [os.path.join(test_img_dir, img) for img in all_imgs[:5]]

if len(test_images) == 0:
    print("⚠️  未找到测试图片")
    sys.exit(1)

print(f"\n🖼️  测试 {len(test_images)} 张图片...")

# 创建输出目录
output_dir = "output/hand_bbox_cascade_test"
os.makedirs(output_dir, exist_ok=True)

# 统计信息
total_left = 0
total_right = 0
total_both = 0
total_none = 0

for img_path in test_images:
    print(f"\n处理: {os.path.basename(img_path)}")
    
    # 检测手部bbox
    result = detect_hand_bboxes(detector_tuple, img_path, conf_thr=0.5)
    
    # 打印结果
    print(f"  左手: {result['left_hand']}")
    print(f"  左手缺失: {result['left_hand_missing']}")
    print(f"  右手: {result['right_hand']}")
    print(f"  右手缺失: {result['right_hand_missing']}")
    
    # 统计
    has_left = not result['left_hand_missing']
    has_right = not result['right_hand_missing']
    
    if has_left:
        total_left += 1
    if has_right:
        total_right += 1
    if has_left and has_right:
        total_both += 1
    if not has_left and not has_right:
        total_none += 1
    
    # 可视化
    img = cv2.imread(img_path)
    if img is not None:
        # 画左手bbox（绿色）
        if not result['left_hand_missing']:
            bbox = result['left_hand']
            x1, y1, x2, y2, score = bbox
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
            cv2.putText(img, f'Left: {score:.2f}', (int(x1), int(y1)-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 画右手bbox（蓝色）
        if not result['right_hand_missing']:
            bbox = result['right_hand']
            x1, y1, x2, y2, score = bbox
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 3)
            cv2.putText(img, f'Right: {score:.2f}', (int(x1), int(y1)-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # 保存
        output_path = os.path.join(output_dir, os.path.basename(img_path))
        cv2.imwrite(output_path, img)
        print(f"  ✅ 保存可视化: {output_path}")

print("\n" + "=" * 80)
print("📊 检测统计:")
print(f"   总图片数: {len(test_images)}")
print(f"   检测到左手: {total_left} ({total_left/len(test_images)*100:.1f}%)")
print(f"   检测到右手: {total_right} ({total_right/len(test_images)*100:.1f}%)")
print(f"   检测到双手: {total_both} ({total_both/len(test_images)*100:.1f}%)")
print(f"   未检测到手: {total_none} ({total_none/len(test_images)*100:.1f}%)")
print("=" * 80)
print(f"✅ 测试完成！可视化结果保存在: {output_dir}")
print("=" * 80)
