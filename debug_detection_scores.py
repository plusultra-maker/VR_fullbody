#!/usr/bin/env python
"""
调试手部检测的得分情况
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'mmpose'))

import cv2
import numpy as np
from mmdet.apis import init_detector, inference_detector

def test_detection_with_all_scores():
    """测试检测并显示所有得分"""
    
    # 初始化检测器
    det_config = 'pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_1class.py'
    det_checkpoint = 'pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth'
    
    print("初始化Cascade R-CNN检测器...")
    det_model = init_detector(det_config, det_checkpoint, device='cuda:0')
    print("✓ 检测器初始化完成\n")
    
    # 测试图片
    test_images = [
        ('/home/boyang_intern/images/highbmi_5000/highbmi_image_ego/seq_002669_frame_0115_ego.png', 'POV'),
        ('/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd/seq_000000_frame_0210_3rd.png', '3rd'),
    ]
    
    for img_path, view_type in test_images:
        print(f"\n{'='*60}")
        print(f"测试图片: {view_type} - {os.path.basename(img_path)}")
        print('='*60)
        
        if not os.path.exists(img_path):
            print(f"✗ 图片不存在: {img_path}")
            continue
        
        img = cv2.imread(img_path)
        print(f"图片尺寸: {img.shape}")
        
        # 运行检测
        print("\n运行Cascade R-CNN检测...")
        det_results = inference_detector(det_model, img)
        
        # 打印原始检测结果结构
        print(f"\ndet_results类型: {type(det_results)}")
        if isinstance(det_results, list):
            print(f"det_results长度: {len(det_results)}")
            for i, result in enumerate(det_results):
                print(f"  Class {i}: shape={result.shape}, dtype={result.dtype}")
                if len(result) > 0:
                    print(f"    前5个检测框:")
                    for j, bbox in enumerate(result[:5]):
                        x1, y1, x2, y2, score = bbox
                        print(f"      [{j}] bbox=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}], score={score:.4f}")
        
        # 获取手部类别的检测结果 (class 0)
        if isinstance(det_results, list) and len(det_results) > 0:
            hand_detections = det_results[0]  # Class 0 = hand
            
            print(f"\n手部检测结果 (class 0):")
            print(f"  总检测数: {len(hand_detections)}")
            
            if len(hand_detections) > 0:
                scores = hand_detections[:, 4]
                print(f"  得分范围: [{scores.min():.4f}, {scores.max():.4f}]")
                print(f"  得分平均值: {scores.mean():.4f}")
                print(f"  得分中位数: {np.median(scores):.4f}")
                
                # 统计不同阈值下的检测数
                for threshold in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
                    count = np.sum(scores > threshold)
                    print(f"  得分 > {threshold:.2f}: {count} 个检测")
                
                # 显示所有检测框
                print(f"\n所有检测框详情:")
                for i, bbox in enumerate(hand_detections):
                    x1, y1, x2, y2, score = bbox
                    w, h = x2 - x1, y2 - y1
                    print(f"  [{i}] bbox=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}], "
                          f"size=[{w:.1f}x{h:.1f}], score={score:.4f}")
            else:
                print("  ✗ 没有检测到任何手部bbox")

if __name__ == '__main__':
    test_detection_with_all_scores()
