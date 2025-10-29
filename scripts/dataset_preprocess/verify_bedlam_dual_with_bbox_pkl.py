#!/usr/bin/env python3
"""
验证BEDLAM Dual-View PKL文件的完整性和格式（含Bbox版本）

检查项：
1. 文件是否能正常加载
2. 数据格式是否正确
3. SMPLX参数维度是否正确
4. Bbox数据是否有效
5. 图片路径是否有效
6. 统计信息和bbox质量分析
"""

import os
import pickle
import argparse
import numpy as np
import cv2
from pathlib import Path


def verify_pkl_with_bbox(pkl_file, img_pov_dir=None, img_3rd_dir=None, visualize=False, vis_output_dir=None):
    """验证PKL文件（含bbox）"""
    
    print("=" * 80)
    print("🔍 BEDLAM Dual-View PKL验证（含Bbox）")
    print("=" * 80)
    print(f"\n📂 PKL文件: {pkl_file}")
    
    # 检查文件存在
    if not os.path.exists(pkl_file):
        print(f"❌ 错误: 文件不存在!")
        return False
    
    file_size = os.path.getsize(pkl_file) / 1024 / 1024
    print(f"   文件大小: {file_size:.2f} MB")
    
    # 加载PKL
    print(f"\n📦 加载PKL文件...")
    try:
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        print(f"   ✅ 成功加载")
    except Exception as e:
        print(f"   ❌ 加载失败: {e}")
        return False
    
    # 检查顶层结构
    print(f"\n🔍 检查数据结构...")
    if 'data_list' not in data:
        print(f"   ❌ 缺少 'data_list' 字段")
        return False
    
    data_list = data['data_list']
    print(f"   ✅ 数据样本数: {len(data_list)}")
    
    if len(data_list) == 0:
        print(f"   ❌ 数据列表为空")
        return False
    
    # 检查第一个样本
    print(f"\n🔍 检查样本格式...")
    sample = data_list[0]
    
    required_fields = [
        'pov_img_path', '3rd_img_path', 
        'bbox_3rd', 'bbox_3rd_raw', 'bbox_quality',
        'smplx_params', 
        'mo2cap2_local_joints', 'renderpeople_local_joints'
    ]
    
    for field in required_fields:
        if field not in sample:
            print(f"   ❌ 缺少字段: {field}")
            return False
        print(f"   ✅ {field}: {type(sample[field])}")
    
    # 检查Bbox数据
    print(f"\n🔍 检查Bbox数据...")
    
    bbox_3rd = sample['bbox_3rd']
    if not isinstance(bbox_3rd, np.ndarray):
        print(f"   ❌ bbox_3rd 不是numpy数组")
        return False
    if bbox_3rd.shape[0] != 4:
        print(f"   ❌ bbox_3rd 格式错误: 期望(4,), 实际{bbox_3rd.shape}")
        return False
    print(f"   ✅ bbox_3rd (processed): {bbox_3rd} [XYWH]")
    
    bbox_3rd_raw = sample['bbox_3rd_raw']
    if not isinstance(bbox_3rd_raw, np.ndarray):
        print(f"   ❌ bbox_3rd_raw 不是numpy数组")
        return False
    if bbox_3rd_raw.shape[0] != 5:
        print(f"   ❌ bbox_3rd_raw 格式错误: 期望(5,), 实际{bbox_3rd_raw.shape}")
        return False
    print(f"   ✅ bbox_3rd_raw (detection): {bbox_3rd_raw} [XYXY + score]")
    
    bbox_quality = sample['bbox_quality']
    if not isinstance(bbox_quality, (float, np.floating)):
        print(f"   ❌ bbox_quality 不是浮点数")
        return False
    print(f"   ✅ bbox_quality: {bbox_quality:.3f}")
    
    # 检查SMPLX参数
    print(f"\n🔍 检查SMPLX参数...")
    smplx_params = sample['smplx_params']
    
    required_smplx_fields = {
        'body_pose': 63,
        'betas': 10,
        'global_orient': 3,
        'transl': 3,
        'left_hand_pose': 45,
        'right_hand_pose': 45,
    }
    
    for field, expected_dim in required_smplx_fields.items():
        if field not in smplx_params:
            print(f"   ❌ 缺少SMPLX字段: {field}")
            return False
        
        param = smplx_params[field]
        if not isinstance(param, np.ndarray):
            print(f"   ❌ {field} 不是numpy数组")
            return False
        
        if param.shape[0] != expected_dim:
            print(f"   ❌ {field} 维度错误: 期望{expected_dim}, 实际{param.shape[0]}")
            return False
        
        print(f"   ✅ {field}: shape={param.shape}, dtype={param.dtype}")
    
    # 检查3D关节
    print(f"\n🔍 检查3D关节...")
    
    mo2cap2_joints = sample['mo2cap2_local_joints']
    if mo2cap2_joints.shape != (15, 3):
        print(f"   ❌ mo2cap2_local_joints 形状错误: {mo2cap2_joints.shape}")
        return False
    print(f"   ✅ mo2cap2_local_joints: {mo2cap2_joints.shape}")
    
    renderpeople_joints = sample['renderpeople_local_joints']
    if renderpeople_joints.shape != (55, 3):
        print(f"   ❌ renderpeople_local_joints 形状错误: {renderpeople_joints.shape}")
        return False
    print(f"   ✅ renderpeople_local_joints: {renderpeople_joints.shape}")
    
    # 检查图片路径和bbox有效性
    if img_pov_dir and img_3rd_dir:
        print(f"\n🔍 检查图片文件和Bbox有效性...")
        
        missing_pov = 0
        missing_3rd = 0
        invalid_bbox_count = 0
        bbox_qualities = []
        
        # 只检查前100个样本（避免太慢）
        check_samples = min(100, len(data_list))
        
        for i in range(check_samples):
            item = data_list[i]
            
            # 检查POV图片
            pov_path = os.path.join(img_pov_dir, item['pov_img_path'])
            if not os.path.exists(pov_path):
                missing_pov += 1
            
            # 检查3rd图片和bbox
            third_path = os.path.join(img_3rd_dir, item['3rd_img_path'])
            if not os.path.exists(third_path):
                missing_3rd += 1
            else:
                # 验证bbox是否在图片范围内
                img = cv2.imread(third_path)
                if img is not None:
                    img_h, img_w = img.shape[:2]
                    bbox = item['bbox_3rd']
                    x, y, w, h = bbox
                    
                    # 检查bbox是否合理
                    if x < 0 or y < 0 or w <= 0 or h <= 0:
                        invalid_bbox_count += 1
                    elif x + w > img_w * 1.5 or y + h > img_h * 1.5:
                        invalid_bbox_count += 1
                    
                    # 收集质量分数
                    bbox_qualities.append(item['bbox_quality'])
        
        if missing_pov > 0:
            print(f"   ⚠️  缺失POV图片: {missing_pov}/{check_samples}")
        else:
            print(f"   ✅ POV图片完整 (检查了{check_samples}个)")
        
        if missing_3rd > 0:
            print(f"   ⚠️  缺失3rd图片: {missing_3rd}/{check_samples}")
        else:
            print(f"   ✅ 3rd图片完整 (检查了{check_samples}个)")
        
        if invalid_bbox_count > 0:
            print(f"   ⚠️  无效bbox: {invalid_bbox_count}/{check_samples}")
        else:
            print(f"   ✅ Bbox全部有效 (检查了{check_samples}个)")
        
        # Bbox质量统计
        if len(bbox_qualities) > 0:
            print(f"\n📊 Bbox质量统计 (前{check_samples}个):")
            print(f"   平均质量: {np.mean(bbox_qualities):.3f}")
            print(f"   最小质量: {np.min(bbox_qualities):.3f}")
            print(f"   最大质量: {np.max(bbox_qualities):.3f}")
            print(f"   中位数: {np.median(bbox_qualities):.3f}")
            
            high_quality = sum([1 for q in bbox_qualities if q >= 0.8])
            medium_quality = sum([1 for q in bbox_qualities if 0.5 <= q < 0.8])
            low_quality = sum([1 for q in bbox_qualities if q < 0.5])
            
            print(f"   高质量 (≥0.8): {high_quality} ({high_quality/len(bbox_qualities)*100:.1f}%)")
            print(f"   中等 (0.5-0.8): {medium_quality} ({medium_quality/len(bbox_qualities)*100:.1f}%)")
            print(f"   低质量 (<0.5): {low_quality} ({low_quality/len(bbox_qualities)*100:.1f}%)")
    
    # 可视化bbox（可选）
    if visualize and vis_output_dir and img_3rd_dir:
        print(f"\n🎨 生成Bbox可视化...")
        os.makedirs(vis_output_dir, exist_ok=True)
        
        vis_count = min(10, len(data_list))
        for i in range(vis_count):
            item = data_list[i]
            third_path = os.path.join(img_3rd_dir, item['3rd_img_path'])
            
            if not os.path.exists(third_path):
                continue
            
            img = cv2.imread(third_path)
            if img is None:
                continue
            
            # 画原始检测框（红色）
            bbox_raw = item['bbox_3rd_raw']
            x1, y1, x2, y2, score = bbox_raw
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(img, f'Raw: {score:.2f}', 
                       (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # 画处理后的框（绿色）
            bbox_proc = item['bbox_3rd']
            x, y, w, h = bbox_proc
            cv2.rectangle(img, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
            cv2.putText(img, f'Processed (Q={item["bbox_quality"]:.2f})', 
                       (int(x), int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 保存
            vis_path = os.path.join(vis_output_dir, f"verify_{item['3rd_img_path']}")
            cv2.imwrite(vis_path, img)
        
        print(f"   ✅ 保存了{vis_count}个可视化图片到: {vis_output_dir}")
    
    # 统计信息
    print(f"\n📊 数据集统计...")
    
    # 序列分布
    seq_nums = set()
    for item in data_list:
        # 从文件名提取序列号
        filename = item['pov_img_path']
        seq_num = filename.split('_')[1]
        seq_nums.add(seq_num)
    
    print(f"   总样本数: {len(data_list)}")
    print(f"   序列数: {len(seq_nums)}")
    print(f"   平均每序列帧数: {len(data_list) / len(seq_nums):.1f}")
    
    # Bbox质量整体统计
    all_bbox_qualities = [item['bbox_quality'] for item in data_list]
    print(f"\n📊 全部Bbox质量统计:")
    print(f"   平均质量: {np.mean(all_bbox_qualities):.3f}")
    print(f"   标准差: {np.std(all_bbox_qualities):.3f}")
    print(f"   最小/最大: {np.min(all_bbox_qualities):.3f} / {np.max(all_bbox_qualities):.3f}")
    
    # 检测失败统计（质量为0或使用整图的情况）
    zero_score_count = sum([1 for item in data_list if item['bbox_3rd_raw'][4] == 0.0])
    print(f"   检测失败(使用整图): {zero_score_count} ({zero_score_count/len(data_list)*100:.1f}%)")
    
    # 显示样本
    print(f"\n📋 样本数据 (第1个):")
    print(f"   POV图片: {sample['pov_img_path']}")
    print(f"   3rd图片: {sample['3rd_img_path']}")
    print(f"   Bbox (processed): x={sample['bbox_3rd'][0]:.1f}, y={sample['bbox_3rd'][1]:.1f}, w={sample['bbox_3rd'][2]:.1f}, h={sample['bbox_3rd'][3]:.1f}")
    print(f"   Bbox (raw): x1={sample['bbox_3rd_raw'][0]:.1f}, y1={sample['bbox_3rd_raw'][1]:.1f}, x2={sample['bbox_3rd_raw'][2]:.1f}, y2={sample['bbox_3rd_raw'][3]:.1f}, score={sample['bbox_3rd_raw'][4]:.3f}")
    print(f"   Bbox质量: {sample['bbox_quality']:.3f}")
    print(f"   Body pose: {sample['smplx_params']['body_pose'][:6]}... (前6维)")
    print(f"   Betas: {sample['smplx_params']['betas'][:5]}... (前5维)")
    
    print(f"\n" + "=" * 80)
    print("✅ 验证通过!")
    print("=" * 80)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Verify BEDLAM dual-view PKL file with bbox')
    parser.add_argument('--pkl_file', type=str, required=True,
                        help='Path to PKL file')
    parser.add_argument('--img_pov_dir', type=str, default=None,
                        help='POV image directory (for checking file existence)')
    parser.add_argument('--img_3rd_dir', type=str, default=None,
                        help='3rd image directory (for checking file existence)')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate bbox visualizations')
    parser.add_argument('--vis_output_dir', type=str, default='./bbox_verify_vis',
                        help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    success = verify_pkl_with_bbox(
        args.pkl_file, 
        args.img_pov_dir, 
        args.img_3rd_dir,
        args.visualize,
        args.vis_output_dir
    )
    
    if not success:
        exit(1)


if __name__ == '__main__':
    main()
