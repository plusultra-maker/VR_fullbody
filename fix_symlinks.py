#!/usr/bin/env python3
"""
修复 data/bedlam_dual/images_3rd 和 images_pov 的符号链接

根据 preprocess_bedlam_dual_with_bbox_with_dual_2D.py 的逻辑，
从两个数据集创建带前缀的符号链接：
1. rp_full_seq_1000_*
2. highbmi_5000_*
"""

import os
import glob
from tqdm import tqdm

# 定义数据源
datasets = [
    {
        'ego_dir': '/home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego',
        '3rd_dir': '/home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd',
        'prefix': 'rp_full_seq_1000_'
    },
    {
        'ego_dir': '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego',
        '3rd_dir': '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd',
        'prefix': 'highbmi_5000_'
    }
]

# 目标目录
target_ego_dir = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego'
target_3rd_dir = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd'
target_pov_dir = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_pov'

# 确保目标目录存在
os.makedirs(target_ego_dir, exist_ok=True)
os.makedirs(target_3rd_dir, exist_ok=True)
os.makedirs(target_pov_dir, exist_ok=True)

print("=" * 80)
print("🔧 修复 BEDLAM Dual 符号链接")
print("=" * 80)

# 处理每个数据集
for dataset in datasets:
    ego_dir = dataset['ego_dir']
    third_dir = dataset['3rd_dir']
    prefix = dataset['prefix']
    
    print(f"\n📦 处理数据集: {prefix[:-1]}")
    print(f"   Ego源: {ego_dir}")
    print(f"   3rd源: {third_dir}")
    
    # 创建 ego/pov 链接
    if os.path.exists(ego_dir):
        ego_images = sorted(glob.glob(os.path.join(ego_dir, '*.png')))
        print(f"   找到 {len(ego_images)} 个ego图片")
        
        for src_path in tqdm(ego_images, desc=f"  创建{prefix}ego链接"):
            filename = os.path.basename(src_path)
            new_filename = f"{prefix}{filename}"
            
            # 创建到 images_ego 的链接
            dst_ego = os.path.join(target_ego_dir, new_filename)
            if not os.path.exists(dst_ego):
                os.symlink(src_path, dst_ego)
            
            # 创建到 images_pov 的链接（同一个文件）
            dst_pov = os.path.join(target_pov_dir, new_filename)
            if not os.path.exists(dst_pov):
                os.symlink(src_path, dst_pov)
    else:
        print(f"   ⚠️  警告: Ego目录不存在")
    
    # 创建 3rd 链接
    if os.path.exists(third_dir):
        third_images = sorted(glob.glob(os.path.join(third_dir, '*.png')))
        print(f"   找到 {len(third_images)} 个3rd图片")
        
        for src_path in tqdm(third_images, desc=f"  创建{prefix}3rd链接"):
            filename = os.path.basename(src_path)
            new_filename = f"{prefix}{filename}"
            
            dst_third = os.path.join(target_3rd_dir, new_filename)
            if not os.path.exists(dst_third):
                os.symlink(src_path, dst_third)
    else:
        print(f"   ⚠️  警告: 3rd目录不存在")

print("\n" + "=" * 80)
print("✅ 符号链接修复完成！")
print("=" * 80)

# 统计结果
ego_count = len(glob.glob(os.path.join(target_ego_dir, '*.png')))
pov_count = len(glob.glob(os.path.join(target_pov_dir, '*.png')))
third_count = len(glob.glob(os.path.join(target_3rd_dir, '*.png')))

print(f"\n📊 最终统计:")
print(f"   images_ego: {ego_count} 个链接")
print(f"   images_pov: {pov_count} 个链接")
print(f"   images_3rd: {third_count} 个链接")
