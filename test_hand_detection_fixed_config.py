#!/usr/bin/env python3
"""
使用修正后的config测试手部检测

修正内容：
1. 使用自包含的config（不依赖_base_继承）
2. test_cfg中score_thr降低到0.001进行调试
3. 支持高分辨率图像（1333x800）
4. 完整的pipeline定义

测试图片：
1. seq_002669_frame_0115_ego.png (POV视角)
2. seq_000000_frame_0210_3rd.png (3rd视角)
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🔧 使用修正后的Config测试手部检测")
print("=" * 80)

# 导入MMDet和MMPose
try:
    from mmdet.apis import init_detector, inference_detector
    from mmpose.apis import init_pose_model, inference_top_down_pose_model
    print("✅ MMDet和MMPose导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# Config和checkpoint路径
det_config = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_1class_fixed.py'
det_checkpoint = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/cascade_rcnn_x101_64x4d_fpn_20e_onehand10k-dac19597_20201030.pth'

pose_config = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/res50_onehand10k_256x256_fixed.py'
pose_checkpoint = '/home/boyang_intern/VR_fullbody/pretrained_models/mmpose/res50_onehand10k_256x256-e67998f6_20200813.pth'

# 检查文件
print("\n📁 检查文件...")
for name, path in [
    ('检测器Config', det_config),
    ('检测器权重', det_checkpoint),
    ('姿态Config', pose_config),
    ('姿态权重', pose_checkpoint)
]:
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"  ✅ {name}: {os.path.basename(path)} ({size_mb:.1f} MB)")
    else:
        print(f"  ❌ {name}不存在: {path}")
        sys.exit(1)

# 初始化模型
print("\n🚀 初始化模型...")
try:
    print("  加载Cascade R-CNN检测器...")
    detector = init_detector(det_config, det_checkpoint, device='cuda:0')
    print("  ✅ 检测器加载成功")
    
    print("  加载ResNet-50姿态估计模型...")
    pose_model = init_pose_model(pose_config, pose_checkpoint, device='cuda:0')
    print("  ✅ 姿态模型加载成功")
except Exception as e:
    print(f"  ❌ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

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

# 创建输出目录
output_dir = "output/hand_detection_fixed_config"
os.makedirs(output_dir, exist_ok=True)

# 测试不同置信度阈值
conf_thresholds = [0.001, 0.01, 0.05, 0.1, 0.3]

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
    if img is None:
        print(f"❌ 无法读取图片")
        continue
    
    h, w = img.shape[:2]
    print(f"✅ 图片尺寸: {w}x{h}")
    
    # 执行检测
    print(f"\n🔍 执行Cascade R-CNN手部检测...")
    det_results = inference_detector(detector, img)
    
    # 解析结果
    if hasattr(det_results, 'pred_instances'):
        # MMDet 3.x
        hand_bboxes = det_results.pred_instances.bboxes.cpu().numpy()
        hand_scores = det_results.pred_instances.scores.cpu().numpy()
        api_version = "3.x"
    else:
        # MMDet 2.x
        api_version = "2.x"
        if isinstance(det_results, tuple):
            det_results = det_results[0]
        
        if isinstance(det_results, list) and len(det_results) > 0:
            class_dets = det_results[0]  # 第0类 = hand
            if len(class_dets) > 0:
                hand_bboxes = class_dets[:, :4]
                hand_scores = class_dets[:, 4]
            else:
                hand_bboxes = np.array([]).reshape(0, 4)
                hand_scores = np.array([])
        else:
            hand_bboxes = np.array([]).reshape(0, 4)
            hand_scores = np.array([])
    
    print(f"✅ 检测完成 (MMDet {api_version})")
    print(f"   原始候选框数量: {len(hand_bboxes)}")
    
    if len(hand_bboxes) == 0:
        print(f"\n⚠️  未检测到任何手部bbox！")
        print(f"   这可能是因为：")
        print(f"   1. 手部在图像中太小")
        print(f"   2. 手部被遮挡")
        print(f"   3. 模型对这种视角/数据分布不适配")
        
        # 保存原图
        output_path = os.path.join(output_dir, f"{test_img['name']}_no_detection.png")
        cv2.imwrite(output_path, img)
        print(f"   ✅ 已保存原图: {output_path}")
        continue
    
    # 显示所有候选框（按置信度排序）
    print(f"\n📊 所有候选框（按置信度从高到低）:")
    print(f"{'序号':<6} {'置信度':<10} {'X1':<8} {'Y1':<8} {'X2':<8} {'Y2':<8} {'宽度':<8} {'高度':<8}")
    print("-" * 80)
    
    sorted_indices = np.argsort(hand_scores)[::-1]
    for rank, idx in enumerate(sorted_indices[:10], 1):
        bbox = hand_bboxes[idx]
        score = hand_scores[idx]
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        print(f"{rank:<6} {score:<10.6f} {x1:<8.1f} {y1:<8.1f} {x2:<8.1f} {y2:<8.1f} {width:<8.1f} {height:<8.1f}")
    
    # 为每个阈值创建可视化
    print(f"\n🎨 生成不同阈值的可视化...")
    for conf_thr in conf_thresholds:
        valid_mask = hand_scores >= conf_thr
        filtered_bboxes = hand_bboxes[valid_mask]
        filtered_scores = hand_scores[valid_mask]
        
        num_passed = len(filtered_bboxes)
        print(f"  阈值 {conf_thr:.3f}: {num_passed} 个bbox")
        
        if num_passed == 0:
            continue
        
        img_vis = img.copy()
        
        # 区分左右手（按x坐标）
        if num_passed >= 2:
            centers_x = [(bbox[0] + bbox[2]) / 2 for bbox in filtered_bboxes]
            sorted_by_x = sorted(enumerate(centers_x), key=lambda x: x[1])
            
            left_idx = sorted_by_x[0][0]
            right_idx = sorted_by_x[1][0]
            
            # 画左手（绿色）
            bbox = filtered_bboxes[left_idx]
            score = filtered_scores[left_idx]
            x1, y1, x2, y2 = bbox.astype(int)
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(img_vis, f'L:{score:.3f}', (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 画右手（蓝色）
            bbox = filtered_bboxes[right_idx]
            score = filtered_scores[right_idx]
            x1, y1, x2, y2 = bbox.astype(int)
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(img_vis, f'R:{score:.3f}', (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
        elif num_passed == 1:
            bbox = filtered_bboxes[0]
            score = filtered_scores[0]
            x1, y1, x2, y2 = bbox.astype(int)
            center_x = (x1 + x2) / 2
            
            is_left = center_x < w / 2
            color = (0, 255, 0) if is_left else (255, 0, 0)
            label = 'L' if is_left else 'R'
            
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(img_vis, f'{label}:{score:.3f}', (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 保存
        output_path = os.path.join(output_dir, 
                                   f"{os.path.splitext(test_img['name'])[0]}_thr{conf_thr:.3f}.png")
        cv2.imwrite(output_path, img_vis)
    
    print(f"  ✅ 可视化已保存到 {output_dir}")

print("\n" + "=" * 80)
print(f"✅ 测试完成！")
print(f"   结果保存在: {output_dir}")
print("=" * 80)
