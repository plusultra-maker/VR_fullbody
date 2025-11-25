#!/usr/bin/env python3
"""
使用LiteHRNet从body bbox检测手部

工作流程：
1. 读取图像
2. 使用已有的body检测器获取body bbox（或使用预先标注的body bbox）
3. 扩展body bbox（1.1x）确保手部不会被裁剪掉
4. 将扩展的body区域作为输入传给LiteHRNet
5. LiteHRNet输出手部21个关键点
6. 从关键点计算手部bbox（min/max坐标+扩展）
7. 将bbox坐标转换回全图坐标系

优势：
- 避免全图检测手部（减少误检）
- 专注于人体区域内的手部
- 适合高分辨率全身图（1024x1024, 1280x720）
- 手部bbox更精准（基于21个关键点）
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🔧 使用LiteHRNet从Body Bbox检测手部")
print("=" * 80)

# 导入MMPose和MMDet
try:
    from mmpose.apis import init_pose_model, inference_top_down_pose_model
    from mmdet.apis import init_detector, inference_detector
    print("✅ MMPose和MMDet导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# 配置文件路径
body_det_config = 'faster_rcnn_r50_fpn_1x_coco.py'  # 使用项目根目录的config
body_det_checkpoint = 'faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'

hand_pose_config = 'pretrained_models/mmpose/litehrnet_w18_coco_wholebody_hand_256x256.py'
hand_pose_checkpoint = 'pretrained_models/mmpose/litehrnet_w18_coco_wholebody_hand_256x256-d6945e6a_20210908.pth'

# 检查文件
print("\n📁 检查文件...")
files_to_check = [
    ('Body检测Config', body_det_config),
    ('Body检测权重', body_det_checkpoint),
    ('Hand姿态Config', hand_pose_config),
    ('Hand姿态权重', hand_pose_checkpoint)
]

all_exist = True
for name, path in files_to_check:
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"  ✅ {name}: {os.path.basename(path)} ({size_mb:.1f} MB)")
    else:
        print(f"  ❌ {name}不存在: {path}")
        all_exist = False

if not all_exist:
    print("\n❌ 缺少必要文件，退出")
    sys.exit(1)

# 初始化模型
print("\n🚀 初始化模型...")
try:
    print("  加载Body检测器（Faster R-CNN）...")
    body_detector = init_detector(body_det_config, body_det_checkpoint, device='cuda:0')
    print("  ✅ Body检测器加载成功")
    
    print("  加载Hand姿态模型（LiteHRNet）...")
    hand_pose_model = init_pose_model(hand_pose_config, hand_pose_checkpoint, device='cuda:0')
    print("  ✅ Hand姿态模型加载成功")
except Exception as e:
    print(f"  ❌ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


def keypoints_to_bbox(keypoints, enlarge_ratio=1.25, min_size=50, vis_thr=0.1):
    """
    从关键点计算bbox
    
    Args:
        keypoints: (N, 3) [x, y, confidence]
        enlarge_ratio: bbox扩展比例
        min_size: bbox最小尺寸
        vis_thr: 关键点可见性阈值（降低以处理低置信度的手部检测）
    
    Returns:
        bbox: [x1, y1, x2, y2] or None
    """
    # 过滤低置信度的关键点（降低阈值到0.1）
    valid_kpts = keypoints[keypoints[:, 2] > vis_thr][:, :2]
    
    if len(valid_kpts) < 3:  # 至少需要3个有效关键点
        return None
    
    # 计算边界
    x_min, y_min = valid_kpts.min(axis=0)
    x_max, y_max = valid_kpts.max(axis=0)
    
    # 计算中心和尺寸
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    
    # 确保最小尺寸
    width = max(width, min_size)
    height = max(height, min_size)
    
    # 扩展bbox
    width *= enlarge_ratio
    height *= enlarge_ratio
    
    # 生成正方形bbox（手部通常是正方形）
    size = max(width, height)
    
    bbox = np.array([
        center_x - size / 2,
        center_y - size / 2,
        center_x + size / 2,
        center_y + size / 2
    ])
    
    return bbox


def detect_hands_from_body(img, body_bbox, hand_pose_model, enlarge_body_ratio=1.2):
    """
    从body bbox检测手部
    
    Args:
        img: 原始图像
        body_bbox: Body边界框 [x1, y1, x2, y2]
        hand_pose_model: LiteHRNet手部姿态模型
        enlarge_body_ratio: Body bbox扩展比例（确保手部不被裁剪）
    
    Returns:
        dict: {
            'left_hand_bbox': [x1, y1, x2, y2] or None (全图坐标),
            'right_hand_bbox': [x1, y1, x2, y2] or None (全图坐标),
            'left_hand_keypoints': (21, 3) or None (全图坐标),
            'right_hand_keypoints': (21, 3) or None (全图坐标),
        }
    """
    img_h, img_w = img.shape[:2]
    
    # 扩展body bbox
    x1, y1, x2, y2 = body_bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    width = (x2 - x1) * enlarge_body_ratio
    height = (y2 - y1) * enlarge_body_ratio
    
    x1_exp = max(0, center_x - width / 2)
    y1_exp = max(0, center_y - height / 2)
    x2_exp = min(img_w, center_x + width / 2)
    y2_exp = min(img_h, center_y + height / 2)
    
    # 裁剪body区域
    body_crop = img[int(y1_exp):int(y2_exp), int(x1_exp):int(x2_exp)]
    crop_h, crop_w = body_crop.shape[:2]
    
    if crop_w < 50 or crop_h < 50:
        print("    ⚠️  Body crop太小，跳过")
        return {'left_hand_bbox': None, 'right_hand_bbox': None,
                'left_hand_keypoints': None, 'right_hand_keypoints': None}
    
    # 构造person_results（MMPose需要的格式）
    person_results = [{'bbox': np.array([0, 0, crop_w, crop_h, 1.0])}]
    
    # 使用LiteHRNet检测手部关键点
    try:
        pose_results, _ = inference_top_down_pose_model(
            hand_pose_model,
            body_crop,
            person_results,
            bbox_thr=0.0,
            format='xyxy',
            dataset='TopDownCocoWholeBodyHandDataset',
            dataset_info=hand_pose_model.cfg.dataset_info,
            return_heatmap=False,
            outputs=None
        )
    except Exception as e:
        print(f"    ⚠️  Hand姿态估计失败: {e}")
        import traceback
        traceback.print_exc()
        return {'left_hand_bbox': None, 'right_hand_bbox': None,
                'left_hand_keypoints': None, 'right_hand_keypoints': None}
    
    if not pose_results or len(pose_results) == 0:
        print("    ⚠️  未检测到手部关键点")
        return {'left_hand_bbox': None, 'right_hand_bbox': None,
                'left_hand_keypoints': None, 'right_hand_keypoints': None}
    
    # 解析结果
    keypoints = pose_results[0]['keypoints']  # (21, 3) [x, y, confidence]
    
    # 转换到全图坐标
    keypoints_global = keypoints.copy()
    keypoints_global[:, 0] += x1_exp
    keypoints_global[:, 1] += y1_exp
    
    # 从关键点计算bbox
    hand_bbox = keypoints_to_bbox(keypoints, enlarge_ratio=1.25)
    
    if hand_bbox is None:
        print("    ⚠️  无法从关键点计算bbox")
        return {'left_hand_bbox': None, 'right_hand_bbox': None,
                'left_hand_keypoints': None, 'right_hand_keypoints': None}
    
    # 转换到全图坐标
    hand_bbox_global = hand_bbox.copy()
    hand_bbox_global[0] += x1_exp
    hand_bbox_global[1] += y1_exp
    hand_bbox_global[2] += x1_exp
    hand_bbox_global[3] += y1_exp
    
    # 判断是左手还是右手（基于bbox中心位置）
    bbox_center_x = (hand_bbox_global[0] + hand_bbox_global[2]) / 2
    
    if bbox_center_x < img_w / 2:
        # 左手
        return {
            'left_hand_bbox': hand_bbox_global,
            'right_hand_bbox': None,
            'left_hand_keypoints': keypoints_global,
            'right_hand_keypoints': None
        }
    else:
        # 右手
        return {
            'left_hand_bbox': None,
            'right_hand_bbox': hand_bbox_global,
            'left_hand_keypoints': None,
            'right_hand_keypoints': keypoints_global
        }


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

output_dir = "output/hand_detection_litehrnet"
os.makedirs(output_dir, exist_ok=True)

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
    h, w = img.shape[:2]
    print(f"✅ 图片尺寸: {w}x{h}")
    
    # Step 1: 检测body bbox
    print(f"\n🔍 Step 1: 检测Body bbox...")
    det_results = inference_detector(body_detector, img)
    
    # 解析body检测结果（person类 = index 0）
    if hasattr(det_results, 'pred_instances'):
        bboxes = det_results.pred_instances.bboxes.cpu().numpy()
        scores = det_results.pred_instances.scores.cpu().numpy()
        labels = det_results.pred_instances.labels.cpu().numpy()
        person_mask = labels == 0  # person class
    else:
        if isinstance(det_results, tuple):
            det_results = det_results[0]
        if isinstance(det_results, list) and len(det_results) > 0:
            person_dets = det_results[0]  # person class = index 0
            if len(person_dets) > 0:
                bboxes = person_dets[:, :4]
                scores = person_dets[:, 4]
                person_mask = scores > 0.5
            else:
                bboxes = np.array([]).reshape(0, 4)
                scores = np.array([])
                person_mask = np.array([], dtype=bool)
        else:
            bboxes = np.array([]).reshape(0, 4)
            scores = np.array([])
            person_mask = np.array([], dtype=bool)
    
    body_bboxes = bboxes[person_mask]
    body_scores = scores[person_mask]
    
    if len(body_bboxes) == 0:
        print(f"  ⚠️  未检测到人体，跳过")
        continue
    
    # 选择置信度最高的body bbox
    best_idx = np.argmax(body_scores)
    body_bbox = body_bboxes[best_idx]
    body_score = body_scores[best_idx]
    
    print(f"  ✅ Body bbox: [{body_bbox[0]:.1f}, {body_bbox[1]:.1f}, {body_bbox[2]:.1f}, {body_bbox[3]:.1f}], score={body_score:.3f}")
    
    # Step 2: 从body bbox检测手部
    print(f"\n🔍 Step 2: 从Body区域检测手部...")
    hand_results = detect_hands_from_body(img, body_bbox, hand_pose_model, enlarge_body_ratio=1.2)
    
    # 可视化
    img_vis = img.copy()
    
    # 画body bbox（黄色虚线）
    x1, y1, x2, y2 = body_bbox.astype(int)
    cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_4)
    cv2.putText(img_vis, f'Body: {body_score:.2f}', (x1, y1-10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # 画手部bbox和关键点
    if hand_results['left_hand_bbox'] is not None:
        bbox = hand_results['left_hand_bbox'].astype(int)
        kpts = hand_results['left_hand_keypoints']
        
        cv2.rectangle(img_vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 3)
        cv2.putText(img_vis, 'Left Hand', (bbox[0], bbox[1]-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 画关键点
        for kpt in kpts:
            if kpt[2] > 0.1:  # 降低可见性阈值
                cv2.circle(img_vis, (int(kpt[0]), int(kpt[1])), 2, (0, 255, 0), -1)
        
        print(f"  ✅ 左手: bbox={bbox}, {len(kpts[kpts[:, 2] > 0.1])} 个有效关键点")
    else:
        print(f"  ⚠️  左手: 未检测到")
    
    if hand_results['right_hand_bbox'] is not None:
        bbox = hand_results['right_hand_bbox'].astype(int)
        kpts = hand_results['right_hand_keypoints']
        
        cv2.rectangle(img_vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 0, 0), 3)
        cv2.putText(img_vis, 'Right Hand', (bbox[0], bbox[1]-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # 画关键点
        for kpt in kpts:
            if kpt[2] > 0.1:  # 降低可见性阈值
                cv2.circle(img_vis, (int(kpt[0]), int(kpt[1])), 2, (255, 0, 0), -1)
        
        print(f"  ✅ 右手: bbox={bbox}, {len(kpts[kpts[:, 2] > 0.1])} 个有效关键点")
    else:
        print(f"  ⚠️  右手: 未检测到")
    
    # 保存
    output_path = os.path.join(output_dir, f"{os.path.splitext(test_img['name'])[0]}_litehrnet.png")
    cv2.imwrite(output_path, img_vis)
    print(f"\n✅ 可视化已保存: {output_path}")

print("\n" + "=" * 80)
print(f"✅ 测试完成！结果保存在: {output_dir}")
print("=" * 80)
