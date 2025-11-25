#!/usr/bin/env python3
"""快速测试LiteHRNet config是否正确"""

import os
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

print("=" * 80)
print("🧪 快速测试LiteHRNet Config")
print("=" * 80)

# 测试1: 加载config
print("\n✓ 测试1: 加载config...")
try:
    from mmcv import Config
    cfg = Config.fromfile('pretrained_models/mmpose/litehrnet_w18_coco_wholebody_hand_256x256.py')
    print(f"  ✅ Config加载成功")
    print(f"  - Model type: {cfg.model.type}")
    print(f"  - Backbone: {cfg.model.backbone.type}")
    print(f"  - Keypoint head out_channels: {cfg.model.keypoint_head.out_channels}")
    print(f"  - Dataset info: {cfg.dataset_info['dataset_name']}")
    print(f"  - Sigmas length: {len(cfg.dataset_info['sigmas'])}")
    print(f"  - Test pipeline steps: {len(cfg.test_pipeline)}")
    for i, step in enumerate(cfg.test_pipeline):
        print(f"    {i+1}. {step['type']}")
except Exception as e:
    print(f"  ❌ Config加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试2: 初始化模型
print("\n✓ 测试2: 初始化模型...")
try:
    from mmpose.apis import init_pose_model
    model = init_pose_model(
        'pretrained_models/mmpose/litehrnet_w18_coco_wholebody_hand_256x256.py',
        'pretrained_models/mmpose/litehrnet_w18_coco_wholebody_hand_256x256-d6945e6a_20210908.pth',
        device='cuda:0'
    )
    print(f"  ✅ 模型初始化成功")
    print(f"  - Model on device: {next(model.parameters()).device}")
except Exception as e:
    print(f"  ❌ 模型初始化失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试3: 推理一张图片
print("\n✓ 测试3: 推理测试...")
try:
    import cv2
    import numpy as np
    from mmpose.apis import inference_top_down_pose_model
    
    # 读取图片
    img_path = '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego/seq_002669_frame_0115_ego.png'
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"  - 图片尺寸: {w}x{h}")
    
    # 模拟body bbox（使用整张图的中间部分）
    person_results = [{'bbox': np.array([w*0.2, h*0.3, w*0.8, h*0.9, 0.95])}]
    
    print(f"  - 执行推理...")
    pose_results, _ = inference_top_down_pose_model(
        model,
        img,
        person_results,
        bbox_thr=0.0,
        format='xyxy',
        dataset='TopDownCocoWholeBodyHandDataset',
        dataset_info=model.cfg.dataset_info,
        return_heatmap=False
    )
    
    if pose_results and len(pose_results) > 0:
        keypoints = pose_results[0]['keypoints']
        valid_kpts = keypoints[keypoints[:, 2] > 0.1]
        print(f"  ✅ 推理成功!")
        print(f"  - 检测到关键点: {len(keypoints)}")
        print(f"  - 有效关键点 (conf>0.1): {len(valid_kpts)}")
        print(f"  - 平均置信度: {keypoints[:, 2].mean():.3f}")
        print(f"  - 最高置信度: {keypoints[:, 2].max():.3f}")
    else:
        print(f"  ⚠️  推理返回空结果")
        
except Exception as e:
    print(f"  ❌ 推理失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✅ 所有测试通过！")
print("=" * 80)
