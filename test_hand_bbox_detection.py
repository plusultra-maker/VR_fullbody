#!/usr/bin/env python3
"""
测试手部bbox检测功能
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from scripts.dataset_preprocess.preprocess_bedlam_dual_with_body_hand_model import init_hand_detector, detect_hand_bboxes
import cv2
import numpy as np

def test_hand_detection():
    """测试手部检测功能"""
    
    print("=" * 80)
    print("🧪 测试手部bbox检测功能")
    print("=" * 80)
    
    # 初始化检测器
    print("\n1️⃣ 初始化RTMPose手部检测器...")
    device = 'cuda' if os.system("nvidia-smi > /dev/null 2>&1") == 0 else 'cpu'
    print(f"   Using device: {device}")
    
    hand_detector = init_hand_detector(device=device)
    
    if hand_detector is None:
        print("❌ 手部检测器初始化失败")
        return
    
    print("✅ 手部检测器初始化成功\n")
    
    # 测试图片路径
    test_images = [
        "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego/seq_000000_frame_0002_ego.png",
        "/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd/seq_000000_frame_0002_3rd.png",
    ]
    
    print("2️⃣ 测试手部检测...")
    
    for img_path in test_images:
        if not os.path.exists(img_path):
            print(f"⚠️  图片不存在: {img_path}")
            continue
        
        print(f"\n📸 处理图片: {os.path.basename(img_path)}")
        
        # 检测手部
        result = detect_hand_bboxes(hand_detector, img_path, conf_thr=0.3)
        
        # 打印结果
        print(f"   左手: {'✅ 检测到' if not result['left_hand_missing'] else '❌ 缺失'}")
        if result['left_hand'] is not None:
            bbox = result['left_hand']
            print(f"      Bbox: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}], Score: {bbox[4]:.3f}")
        
        print(f"   右手: {'✅ 检测到' if not result['right_hand_missing'] else '❌ 缺失'}")
        if result['right_hand'] is not None:
            bbox = result['right_hand']
            print(f"      Bbox: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}], Score: {bbox[4]:.3f}")
        
        # 可视化（可选）
        img = cv2.imread(img_path)
        if img is not None:
            vis_img = img.copy()
            
            # 画左手bbox（绿色）
            if result['left_hand'] is not None:
                bbox = result['left_hand']
                x1, y1, x2, y2 = map(int, bbox[:4])
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis_img, f'Left: {bbox[4]:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 画右手bbox（蓝色）
            if result['right_hand'] is not None:
                bbox = result['right_hand']
                x1, y1, x2, y2 = map(int, bbox[:4])
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(vis_img, f'Right: {bbox[4]:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # 保存可视化结果
            output_dir = "output/hand_bbox_test"
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"hand_bbox_{os.path.basename(img_path)}")
            cv2.imwrite(output_path, vis_img)
            print(f"   💾 可视化结果已保存: {output_path}")
    
    print("\n" + "=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    test_hand_detection()
