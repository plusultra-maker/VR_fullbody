#!/usr/bin/env python3
"""
BEDLAM Baseline数据集更新分割脚本

用于更新GT数据时保持原有分割不变
根据旧的train.pkl和val.pkl的分割方式，将新的bedlam_train_fixed.pkl重新分割
确保分割的一致性（只更新GT，不改变训练/验证集的划分）

用法：
python scripts/dataset_preprocess/split_bedlam_dataset_update.py \
    --input_pkl data/my_bedlam_ego/annotations/bedlam_train_fixed.pkl \
    --old_train_pkl data/my_bedlam_ego/annotations/train.pkl \
    --old_val_pkl data/my_bedlam_ego/annotations/val.pkl \
    --output_dir data/my_bedlam_ego/annotations
"""

import os
import sys
import pickle
import argparse
from pathlib import Path
import numpy as np

# 修复 numpy 版本兼容性问题
# 当加载旧版本 numpy 创建的 pickle 文件时，可能会遇到 numpy._core 模块不存在的问题
# 这是因为 numpy 1.23 之前使用 numpy.core，之后改为 numpy._core
sys.modules['numpy._core'] = np.core
sys.modules['numpy._core._multiarray_umath'] = np.core._multiarray_umath


def load_img_paths_from_pkl(pkl_path):
    """从PKL文件中加载所有img_path形成集合
    
    Args:
        pkl_path: PKL文件路径
    
    Returns:
        img_paths: set of img_path strings
    """
    print(f"   加载: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    elif isinstance(data, list):
        data_list = data
    else:
        raise ValueError(f"Unknown PKL format")
    
    img_paths = set()
    for item in data_list:
        img_paths.add(item['img_path'])
    
    print(f"      -> {len(img_paths)} 个样本")
    return img_paths


def split_by_old_split(input_pkl, train_img_paths, val_img_paths):
    """按照旧的分割方式分割新数据
    
    Args:
        input_pkl: 新的完整PKL文件路径
        train_img_paths: 旧训练集中的img_path集合
        val_img_paths: 旧验证集中的img_path集合
    
    Returns:
        train_list, val_list: 分割后的数据列表
    """
    print(f"\n📂 加载新数据: {input_pkl}")
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    elif isinstance(data, list):
        data_list = data
    else:
        raise ValueError(f"Unknown PKL format")
    
    print(f"   Total samples: {len(data_list)}")
    
    # 按照旧的分割来分割新数据
    train_list = []
    val_list = []
    unmatched = []
    
    for item in data_list:
        img_path = item['img_path']
        
        if img_path in train_img_paths:
            train_list.append(item)
        elif img_path in val_img_paths:
            val_list.append(item)
        else:
            unmatched.append(img_path)
    
    print(f"\n📊 分割结果:")
    print(f"   Train: {len(train_list)} samples ({len(train_list)/len(data_list)*100:.1f}%)")
    print(f"   Val:   {len(val_list)} samples ({len(val_list)/len(data_list)*100:.1f}%)")
    
    if unmatched:
        print(f"   ⚠️  Unmatched: {len(unmatched)} samples")
        print(f"      示例: {unmatched[:3]}")
    
    # 验证是否完全匹配
    if len(train_list) + len(val_list) == len(data_list):
        print(f"   ✅ 完全匹配！所有样本都已分配")
    else:
        missing = len(data_list) - len(train_list) - len(val_list)
        print(f"   ⚠️  缺失: {missing} 个样本未匹配")
    
    return train_list, val_list


def main():
    parser = argparse.ArgumentParser(
        description='Update BEDLAM dataset split while maintaining old split'
    )
    parser.add_argument('--input_pkl', type=str, required=True,
                        help='新的完整PKL文件 (e.g., bedlam_train_fixed.pkl)')
    parser.add_argument('--old_train_pkl', type=str, required=True,
                        help='旧的train.pkl路径（用于参考分割）')
    parser.add_argument('--old_val_pkl', type=str, required=True,
                        help='旧的val.pkl路径（用于参考分割）')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录（将覆盖train.pkl和val.pkl）')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("🔄 BEDLAM数据集更新分割（保持原有分割不变）")
    print("=" * 80)
    
    # 1. 从旧的train.pkl和val.pkl提取img_path
    print(f"\n📂 提取旧分割的img_path...")
    train_img_paths = load_img_paths_from_pkl(args.old_train_pkl)
    val_img_paths = load_img_paths_from_pkl(args.old_val_pkl)
    
    print(f"\n   旧分割统计:")
    print(f"      Train: {len(train_img_paths)} 个样本")
    print(f"      Val:   {len(val_img_paths)} 个样本")
    print(f"      Total: {len(train_img_paths) + len(val_img_paths)} 个样本")
    
    # 检查是否有重复
    overlap = train_img_paths & val_img_paths
    if overlap:
        print(f"   ⚠️  警告: train和val有 {len(overlap)} 个重复样本")
    else:
        print(f"   ✅ train和val无重复")
    
    # 2. 按照旧的分割方式分割新数据
    train_list, val_list = split_by_old_split(
        args.input_pkl, train_img_paths, val_img_paths
    )
    
    # 3. 保存新的分割
    os.makedirs(args.output_dir, exist_ok=True)
    
    train_path = os.path.join(args.output_dir, 'train.pkl')
    val_path = os.path.join(args.output_dir, 'val.pkl')
    
    train_data = {'data_list': train_list}
    val_data = {'data_list': val_list}
    
    print(f"\n💾 保存更新后的分割...")
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"   ✅ Train: {train_path}")
    print(f"      大小: {os.path.getsize(train_path) / 1024 / 1024:.2f} MB")
    print(f"      样本数: {len(train_list)}")
    
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    print(f"   ✅ Val:   {val_path}")
    print(f"      大小: {os.path.getsize(val_path) / 1024 / 1024:.2f} MB")
    print(f"      样本数: {len(val_list)}")
    
    # 4. 验证信息
    print(f"\n📋 验证第一个样本:")
    if train_list:
        sample = train_list[0]
        print(f"   Train第一个样本:")
        print(f"      img_path: {sample['img_path']}")
        print(f"      mo2cap2_joints shape: {sample['mo2cap2_local_joints'].shape}")
        if 'renderpeople_local_joints' in sample:
            print(f"      renderpeople_joints shape: {sample['renderpeople_local_joints'].shape}")
    
    if val_list:
        sample = val_list[0]
        print(f"   Val第一个样本:")
        print(f"      img_path: {sample['img_path']}")
        print(f"      mo2cap2_joints shape: {sample['mo2cap2_local_joints'].shape}")
        if 'renderpeople_local_joints' in sample:
            print(f"      renderpeople_joints shape: {sample['renderpeople_local_joints'].shape}")
    
    print("\n" + "=" * 80)
    print("✅ 数据集更新分割完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
