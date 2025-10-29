#!/usr/bin/env python3
"""
测试预处理脚本：只处理前500帧生成小的pkl文件
然后可以快速验证修复是否正确
"""

import os
import sys
import glob
import pickle
import numpy as np
import torch
import cv2
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# 导入必要的函数
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox import (
    scan_image_pairs, load_smplx_annotations, load_smplx_model,
    init_mmdet_detector, detect_person_bbox_batch,
    smplx_forward, extract_mo2cap2_joints, extract_wholebody_joints,
    xyxy_to_xywh, process_bbox, assess_bbox_quality
)

def test_preprocess_small():
    """处理前500帧进行快速测试"""
    
    print("=" * 80)
    print("🧪 测试预处理：处理前500帧")
    print("=" * 80)
    
    # 配置
    pov_img_dir = '/home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov'
    third_img_dir = '/home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat'
    smplx_dir = '/home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz'
    smplx_model_dir = '/home/boyang_intern/VR_fullbody/human_models'
    output_pkl = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/test_output/test_500frames.pkl'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 128
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
    
    print(f"\n📂 配置:")
    print(f"   设备: {device}")
    print(f"   批大小: {batch_size}")
    print(f"   输出: {output_pkl}")
    
    # 步骤1: 扫描图片
    print("\n" + "=" * 80)
    print("🔍 扫描图片")
    print("=" * 80)
    all_pairs = scan_image_pairs(pov_img_dir, third_img_dir)
    test_pairs = all_pairs[:500]  # 只取前500帧
    print(f"✅ 使用前 {len(test_pairs)} 帧进行测试")
    
    # 步骤2: 加载SMPLX标注
    print("\n" + "=" * 80)
    print("📦 加载SMPLX标注")
    print("=" * 80)
    seq_data_dict = load_smplx_annotations(smplx_dir, test_pairs)
    
    # 步骤3: 加载SMPLX模型
    print("\n" + "=" * 80)
    print("📦 加载SMPLX模型")
    print("=" * 80)
    smplx_models = {}
    for gender in ['male', 'female']:
        print(f"   Loading {gender} model...")
        smplx_models[gender] = load_smplx_model(smplx_model_dir, gender, device)
    print("✅ SMPLX models loaded")
    
    # 步骤4: 初始化检测器
    print("\n" + "=" * 80)
    print("📦 初始化MMDetection检测器")
    print("=" * 80)
    detector = init_mmdet_detector(None, None, device)
    print("✅ Detector initialized")
    
    # 步骤5: 批量bbox检测
    print("\n" + "=" * 80)
    print("🔍 批量检测bbox")
    print("=" * 80)
    third_img_paths = [os.path.join(third_img_dir, pair['3rd_path']) for pair in test_pairs]
    
    all_bboxes = []
    num_batches = (len(third_img_paths) + batch_size - 1) // batch_size
    for batch_idx in range(num_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(third_img_paths))
        batch_paths = third_img_paths[batch_start:batch_end]
        
        print(f"   Batch {batch_idx + 1}/{num_batches}: {len(batch_paths)} images", end=' ... ')
        batch_bboxes = detect_person_bbox_batch(detector, batch_paths, conf_thr=0.5, device=device)
        all_bboxes.extend(batch_bboxes)
        print("✅")
    
    print(f"✅ 检测完成: {len(all_bboxes)} 个bbox")
    
    # 步骤6: 处理数据和提取关节
    print("\n" + "=" * 80)
    print("⚙️  处理帧和提取关节")
    print("=" * 80)
    
    data_list = []
    skipped_count = 0
    bbox_failed_count = 0
    bbox_quality_stats = []
    
    for idx, (pair, bbox_raw) in enumerate(zip(test_pairs, all_bboxes)):
        if (idx + 1) % 50 == 0:
            print(f"   处理: {idx + 1}/{len(test_pairs)}", end=' ... ')
        
        seq_num = pair['seq_num']
        frame_num = pair['frame_num']
        
        if seq_num not in seq_data_dict:
            skipped_count += 1
            continue
        
        seq_data = seq_data_dict[seq_num]
        frame_id = int(frame_num)
        
        if frame_id >= len(seq_data['poses']):
            skipped_count += 1
            continue
        
        gender = seq_data['gender']
        if gender not in ['male', 'female']:
            skipped_count += 1
            continue
        
        # 提取SMPLX参数（使用修复后的切片）
        poses_frame = seq_data['poses'][frame_id].astype(np.float32)
        
        smplx_params = {
            'body_pose': poses_frame[3:66],
            'betas': seq_data['betas'].astype(np.float32),
            'global_orient': seq_data['global_ori'][frame_id].astype(np.float32),
            'transl': seq_data['trans'][frame_id].astype(np.float32),
            'jaw_pose': poses_frame[66:69],
            'left_eye_pose': poses_frame[69:72],
            'right_eye_pose': poses_frame[72:75],
            'left_hand_pose': poses_frame[75:120],
            'right_hand_pose': poses_frame[120:165],
        }
        
        # SMPLX前向传播
        try:
            smplx_model = smplx_models[gender]
            joints_3d = smplx_forward(smplx_model, smplx_params, device)
            
            # 提取关节
            mo2cap2_joints = extract_mo2cap2_joints(joints_3d)
            wholebody_joints = extract_wholebody_joints(joints_3d)
            
        except Exception as e:
            print(f"\n❌ SMPLX forward error for {pair['3rd_path']}: {e}")
            skipped_count += 1
            continue
        
        # 处理bbox
        if bbox_raw is None:
            img = cv2.imread(os.path.join(third_img_dir, pair['3rd_path']))
            if img is None:
                skipped_count += 1
                continue
            img_h, img_w = img.shape[:2]
            bbox_raw = np.array([0, 0, img_w, img_h, 0.0], dtype=np.float32)
            bbox_failed_count += 1
        else:
            img = cv2.imread(os.path.join(third_img_dir, pair['3rd_path']))
            if img is None:
                skipped_count += 1
                continue
            img_h, img_w = img.shape[:2]
        
        # 转换和处理bbox
        bbox_xywh = xyxy_to_xywh(bbox_raw)
        bbox_processed = process_bbox(bbox_xywh, img_w, img_h, ratio=1.25, aspect_ratio=192/256)
        
        if bbox_processed is None:
            margin = 0.1
            bbox_processed = np.array([
                img_w * margin,
                img_h * margin,
                img_w * (1 - 2 * margin),
                img_h * (1 - 2 * margin)
            ], dtype=np.float32)
        
        # 评估bbox质量
        bbox_quality = assess_bbox_quality(bbox_processed, (img_h, img_w))
        bbox_quality_stats.append(bbox_quality)
        
        # 构建数据项
        data_item = {
            'pov_img_path': pair['pov_path'],
            '3rd_img_path': pair['3rd_path'],
            'bbox_3rd': bbox_processed.astype(np.float32),
            'bbox_3rd_raw': bbox_raw.astype(np.float32),
            'bbox_quality': float(bbox_quality),
            'depth_path': None,
            'seg_path': None,
            'mo2cap2_local_joints': mo2cap2_joints.astype(np.float32),
            'wholebody_local_joints': wholebody_joints.astype(np.float32),
            'smplx_params': smplx_params,
        }
        
        data_list.append(data_item)
        
        if (idx + 1) % 50 == 0:
            print("✅")
    
    # 保存pkl
    print("\n" + "=" * 80)
    print("💾 保存PKL文件")
    print("=" * 80)
    
    output_data = {'data_list': data_list}
    with open(output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"✅ 保存到: {output_pkl}")
    print(f"   文件大小: {os.path.getsize(output_pkl) / 1024 / 1024:.2f} MB")
    
    # 统计信息
    print("\n" + "=" * 80)
    print("📊 统计信息")
    print("=" * 80)
    print(f"   处理的帧数: {len(data_list)}")
    print(f"   跳过的帧数: {skipped_count}")
    print(f"   Bbox检测失败: {bbox_failed_count}")
    
    if len(bbox_quality_stats) > 0:
        print(f"\n📊 Bbox质量统计:")
        print(f"   平均: {np.mean(bbox_quality_stats):.3f}")
        print(f"   最小: {np.min(bbox_quality_stats):.3f}")
        print(f"   最大: {np.max(bbox_quality_stats):.3f}")
        print(f"   中位数: {np.median(bbox_quality_stats):.3f}")
    
    # 样本检查
    print("\n" + "=" * 80)
    print("🔍 样本检查")
    print("=" * 80)
    
    if len(data_list) > 0:
        sample = data_list[0]
        print(f"\n第一帧数据检查:")
        print(f"   POV: {sample['pov_img_path']}")
        print(f"   3rd: {sample['3rd_img_path']}")
        
        # 检查wholebody joints
        wb = sample['wholebody_local_joints']
        print(f"\n   Wholebody joints shape: {wb.shape}")
        
        # 检查pelvis是否在原点
        pelvis = wb[0]
        print(f"   Pelvis (joint 0): [{pelvis[0]:.6f}, {pelvis[1]:.6f}, {pelvis[2]:.6f}]")
        
        if np.allclose(pelvis, 0.0, atol=1e-5):
            print(f"   ✅ Pelvis在原点 - Local坐标正确！")
        else:
            print(f"   ❌ Pelvis不在原点 - 问题！")
        
        # 检查手部（ring finger）
        print(f"\n   左手Ring Finger (joints 34-36):")
        for i in range(3):
            joint = wb[34 + i]
            print(f"      Joint {34+i}: [{joint[0]:.3f}, {joint[1]:.3f}, {joint[2]:.3f}]")
        
        # Mo2Cap2检查
        mo2 = sample['mo2cap2_local_joints']
        print(f"\n   Mo2Cap2 joints shape: {mo2.shape}")
        neck = mo2[0]
        print(f"   Neck (joint 0): [{neck[0]:.3f}, {neck[1]:.3f}, {neck[2]:.3f}]")
    
    print("\n" + "=" * 80)
    print("✅ 测试预处理完成！")
    print("=" * 80)
    print("\n下一步：可视化验证")
    print(f"运行以下命令检查数据:")
    print(f"\npython scripts/dataset_preprocess/visualize_pkl_55joint_interactive.py \\")
    print(f"  --pkl {output_pkl} \\")
    print(f"  --num-samples 3 \\")
    print(f"  --output-dir output/test_visualization_500")

if __name__ == '__main__':
    test_preprocess_small()
