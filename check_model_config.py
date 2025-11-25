#!/usr/bin/env python
"""
检查模型权重和类别设置
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'mmpose'))

import torch
from mmdet.apis import init_detector

def check_model_config():
    """检查模型配置"""
    
    det_config = 'pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_1class.py'
    det_checkpoint = 'pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth'
    
    print("初始化检测器...")
    det_model = init_detector(det_config, det_checkpoint, device='cuda:0')
    
    print("\n模型配置信息:")
    print(f"  模型类型: {type(det_model).__name__}")
    print(f"  CLASSES: {det_model.CLASSES}")
    
    # 检查权重文件
    print("\n检查权重文件...")
    checkpoint = torch.load(det_checkpoint, map_location='cpu')
    
    print(f"  权重文件包含的key: {checkpoint.keys()}")
    
    if 'meta' in checkpoint:
        print(f"\n  Meta信息:")
        for k, v in checkpoint['meta'].items():
            print(f"    {k}: {v}")
    
    # 检查bbox_head的输出维度
    print("\n检查模型结构:")
    roi_head = det_model.roi_head
    print(f"  RoI Head类型: {type(roi_head).__name__}")
    print(f"  Bbox Head数量: {len(roi_head.bbox_head)}")
    
    for i, bbox_head in enumerate(roi_head.bbox_head):
        print(f"\n  Bbox Head [{i}]:")
        print(f"    类型: {type(bbox_head).__name__}")
        print(f"    num_classes: {bbox_head.num_classes}")
        print(f"    fc_cls weight shape: {bbox_head.fc_cls.weight.shape}")
        print(f"    fc_reg weight shape: {bbox_head.fc_reg.weight.shape}")
    
    # 检查test_cfg
    print(f"\ntest_cfg:")
    print(f"  rcnn.score_thr: {det_model.test_cfg.rcnn.score_thr}")
    print(f"  rcnn.nms.iou_threshold: {det_model.test_cfg.rcnn.nms.iou_threshold}")
    print(f"  rcnn.max_per_img: {det_model.test_cfg.rcnn.max_per_img}")
    print(f"  rpn.nms_pre: {det_model.test_cfg.rpn.nms_pre}")
    print(f"  rpn.max_per_img: {det_model.test_cfg.rpn.max_per_img}")

if __name__ == '__main__':
    check_model_config()
