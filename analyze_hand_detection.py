#!/usr/bin/env python3
"""
分析原始检测结果，找出最佳过滤参数

目标：
1. 可视化所有原始检测框
2. 分析bbox尺寸分布
3. 找到合理的过滤阈值
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from mmdet.apis import init_detector, inference_detector

# Config和checkpoint路径
det_config = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_1class_fixed.py'
det_checkpoint = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth'

print("加载检测器...")
detector = init_detector(det_config, det_checkpoint, device='cuda:0')

test_images = [
    {
        'path': '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego/seq_002669_frame_0115_ego.png',
        'name': 'POV'
    },
    {
        'path': '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd/seq_000000_frame_0210_3rd.png',
        'name': '3rd'
    }
]

output_dir = "output/hand_detection_analysis"
os.makedirs(output_dir, exist_ok=True)

# 测试多个score阈值
score_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

for test_img in test_images:
    img_path = test_img['path']
    if not os.path.exists(img_path):
        continue
    
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    print(f"\n{'='*80}")
    print(f"图片: {test_img['name']} ({w}x{h})")
    print(f"{'='*80}")
    
    # 检测
    det_results = inference_detector(detector, img)
    
    # 解析
    if hasattr(det_results, 'pred_instances'):
        bboxes = det_results.pred_instances.bboxes.cpu().numpy()
        scores = det_results.pred_instances.scores.cpu().numpy()
    else:
        if isinstance(det_results, tuple):
            det_results = det_results[0]
        if isinstance(det_results, list) and len(det_results) > 0:
            class_dets = det_results[0]
            if len(class_dets) > 0:
                bboxes = class_dets[:, :4]
                scores = class_dets[:, 4]
            else:
                bboxes = np.array([]).reshape(0, 4)
                scores = np.array([])
    
    print(f"\n原始检测: {len(bboxes)} 个bbox")
    print(f"\n{'ID':<4} {'Score':<8} {'X1':<8} {'Y1':<8} {'X2':<8} {'Y2':<8} {'Width':<8} {'Height':<8} {'W%':<8} {'H%':<8} {'Aspect':<8}")
    print("-" * 100)
    
    sorted_idx = np.argsort(scores)[::-1]
    for i, idx in enumerate(sorted_idx):
        bbox = bboxes[idx]
        score = scores[idx]
        x1, y1, x2, y2 = bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        w_ratio = bbox_w / w * 100
        h_ratio = bbox_h / h * 100
        aspect = bbox_w / bbox_h if bbox_h > 0 else 0
        
        print(f"{i:<4} {score:<8.4f} {x1:<8.1f} {y1:<8.1f} {x2:<8.1f} {y2:<8.1f} {bbox_w:<8.1f} {bbox_h:<8.1f} {w_ratio:<8.1f} {h_ratio:<8.1f} {aspect:<8.2f}")
    
    # 为每个阈值可视化
    for thr in score_thresholds:
        mask = scores >= thr
        img_vis = img.copy()
        
        valid_bboxes = bboxes[mask]
        valid_scores = scores[mask]
        
        print(f"\n阈值 {thr:.1f}: {len(valid_bboxes)} 个bbox")
        
        # 画所有bbox
        for i, (bbox, score) in enumerate(zip(valid_bboxes, valid_scores)):
            x1, y1, x2, y2 = bbox.astype(int)
            
            # 根据位置分配颜色
            center_x = (x1 + x2) / 2
            if center_x < w / 2:
                color = (0, 255, 0)  # 绿色 = 左侧
                label = f'L{i}'
            else:
                color = (255, 0, 0)  # 蓝色 = 右侧
                label = f'R{i}'
            
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_vis, f'{label}:{score:.2f}', (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        output_path = os.path.join(output_dir, f"{test_img['name']}_thr{thr:.1f}.png")
        cv2.imwrite(output_path, img_vis)
        print(f"  保存: {output_path}")

print(f"\n✅ 分析完成！结果保存在: {output_dir}")
