#!/usr/bin/env python3
"""
可视化bbox检测失败的案例
"""

import os
import cv2
import sys
from mmdet.apis import init_detector, inference_detector

def visualize_failed_case(img_path, detector, conf_thr=0.5):
    """可视化单个失败案例"""
    print(f"\n分析图像: {img_path}")
    print("=" * 60)
    
    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        print("❌ 无法读取图像!")
        return
    
    print(f"✅ 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    
    # 检测
    result = inference_detector(detector, img)
    
    # 获取检测结果
    if hasattr(result, 'pred_instances'):
        pred_instances = result.pred_instances
        bboxes = pred_instances.bboxes.cpu().numpy()
        scores = pred_instances.scores.cpu().numpy()
        labels = pred_instances.labels.cpu().numpy()
    else:
        print("❌ 未知的结果格式")
        return
    
    print(f"检测到 {len(bboxes)} 个目标")
    
    # 分析person类别
    person_mask = labels == 0
    person_count = person_mask.sum()
    
    print(f"其中person类别: {person_count} 个")
    
    if person_count > 0:
        person_bboxes = bboxes[person_mask]
        person_scores = scores[person_mask]
        
        print(f"\nPerson检测详情:")
        for i, (bbox, score) in enumerate(zip(person_bboxes, person_scores)):
            status = "✅ 通过" if score >= conf_thr else "❌ 被过滤"
            print(f"  [{i+1}] 置信度: {score:.3f} {status}")
            print(f"      bbox: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
        
        # 找出最高置信度
        max_score = person_scores.max()
        print(f"\n最高置信度: {max_score:.3f}")
        print(f"阈值: {conf_thr}")
        
        if max_score < conf_thr:
            print(f"⚠️ 失败原因: 所有person检测的置信度都低于阈值 {conf_thr}")
            print(f"建议: 降低conf_thr到 {max_score:.2f} 以下")
    else:
        print("⚠️ 失败原因: 未检测到任何person类别的目标")
        
        # 显示检测到的其他类别
        if len(bboxes) > 0:
            print("\n检测到的其他类别:")
            unique_labels = set(labels)
            for label in unique_labels:
                count = (labels == label).sum()
                max_score = scores[labels == label].max()
                print(f"  类别{label}: {count}个 (最高置信度: {max_score:.3f})")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python visualize_failed_bbox.py <image_path> [conf_thr]")
        print("\n示例:")
        print("  python visualize_failed_bbox.py data/bedlam_dual/images_3rd/seq_000059_frame_0224_3rd.png")
        print("  python visualize_failed_bbox.py data/bedlam_dual/images_3rd/seq_000059_frame_0224_3rd.png 0.3")
        sys.exit(1)
    
    img_path = sys.argv[1]
    conf_thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    
    # 初始化检测器
    print("初始化检测器...")
    det_config = 'pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py'
    det_checkpoint = 'pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'
    detector = init_detector(det_config, det_checkpoint, device='cuda:0')
    print("✅ 检测器初始化完成\n")
    
    visualize_failed_case(img_path, detector, conf_thr)
