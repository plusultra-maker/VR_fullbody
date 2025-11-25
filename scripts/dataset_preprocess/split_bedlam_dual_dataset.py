#!/usr/bin/env python3
"""
BEDLAM Dual-View数据集分割脚本

支持两种分割模式：
1. 按照baseline分割：使用baseline的train/val.pkl作为参考，确保dual view与baseline对齐
2. 直接按序列分割：按sequence随机分割，保持序列完整性

用法：
# 模式1：基于baseline分割
python split_bedlam_dual_dataset.py \
    --input_pkl data.pkl \
    --baseline_train_pkl baseline_train.pkl \
    --baseline_val_pkl baseline_val.pkl \
    --output_dir output/

# 模式2：直接按序列分割
python split_bedlam_dual_dataset.py \
    --input_pkl data.pkl \
    --output_dir output/ \
    --train_ratio 0.9 \
    --seed 42
"""

import os
import pickle
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict


def parse_sequence_id(img_path):
    """从图像路径中提取序列ID
    
    Args:
        img_path: 如 'seq_000112_frame_0053_ego.png' 或 'seq_000112_frame_0053_3rd.png'
    
    Returns:
        seq_id: 如 '000112'
    """
    filename = Path(img_path).name
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == 'seq':
        return parts[1]
    raise ValueError(f"Cannot parse sequence ID from: {img_path}")


def extract_train_sequences_from_baseline(baseline_train_pkl, baseline_val_pkl):
    """从baseline的train.pkl和val.pkl中提取序列ID
    
    Args:
        baseline_train_pkl: baseline的train.pkl路径
        baseline_val_pkl: baseline的val.pkl路径
    
    Returns:
        train_seqs: set of sequence IDs in train set
        val_seqs: set of sequence IDs in val set
    """
    print(f"\n📂 加载baseline分割...")
    print(f"   Train: {baseline_train_pkl}")
    print(f"   Val:   {baseline_val_pkl}")
    
    train_seqs = set()
    val_seqs = set()
    
    # 加载baseline train
    with open(baseline_train_pkl, 'rb') as f:
        baseline_train = pickle.load(f)
    
    for item in baseline_train['data_list']:
        seq_id = parse_sequence_id(item['img_path'])
        train_seqs.add(seq_id)
    
    # 加载baseline val
    with open(baseline_val_pkl, 'rb') as f:
        baseline_val = pickle.load(f)
    
    for item in baseline_val['data_list']:
        seq_id = parse_sequence_id(item['img_path'])
        val_seqs.add(seq_id)
    
    print(f"   Train sequences: {len(train_seqs)}")
    print(f"   Val sequences: {len(val_seqs)}")
    
    return train_seqs, val_seqs


def split_dual_view_by_sequences(input_pkl, train_ratio=0.9, seed=42):
    """直接按序列分割dual view数据（不依赖baseline）
    
    Args:
        input_pkl: dual view的完整PKL文件
        train_ratio: 训练集比例
        seed: 随机种子
    
    Returns:
        train_list, val_list: 分割后的数据列表
    """
    print(f"\n📂 加载dual view数据: {input_pkl}")
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"   Total samples: {len(data_list)}")
    
    # 按序列ID组织数据
    print(f"\n🔍 分析数据集结构...")
    sequences = defaultdict(list)
    for idx, item in enumerate(data_list):
        # 从pov_img_path提取序列ID
        seq_id = parse_sequence_id(item['pov_img_path'])
        sequences[seq_id].append(idx)
    
    print(f"   序列数: {len(sequences)}")
    print(f"   平均每序列帧数: {len(data_list) / len(sequences):.1f}")
    
    # 统计每个序列的帧数
    seq_frame_counts = {seq_id: len(indices) for seq_id, indices in sequences.items()}
    print(f"   最小序列帧数: {min(seq_frame_counts.values())}")
    print(f"   最大序列帧数: {max(seq_frame_counts.values())}")
    
    # 随机打乱序列ID
    np.random.seed(seed)
    seq_ids = list(sequences.keys())
    np.random.shuffle(seq_ids)
    
    # 按比例分配序列
    total_frames = len(data_list)
    target_train_frames = int(total_frames * train_ratio)
    
    train_indices = []
    val_indices = []
    current_train_frames = 0
    
    for seq_id in seq_ids:
        seq_indices = sequences[seq_id]
        seq_frame_count = len(seq_indices)
        
        # 如果加入训练集后不超过目标，就加入训练集
        if current_train_frames + seq_frame_count <= target_train_frames:
            train_indices.extend(seq_indices)
            current_train_frames += seq_frame_count
        else:
            val_indices.extend(seq_indices)
    
    print(f"\n📊 分割结果:")
    print(f"   Train: {len(train_indices)} samples ({len(train_indices)/total_frames*100:.1f}%)")
    print(f"   Val:   {len(val_indices)} samples ({len(val_indices)/total_frames*100:.1f}%)")
    
    # 提取对应的数据
    train_list = [data_list[i] for i in train_indices]
    val_list = [data_list[i] for i in val_indices]
    
    return train_list, val_list


def split_dual_view_by_baseline(input_pkl, train_seqs, val_seqs):
    """按照baseline的序列分割来分割dual view数据
    
    Args:
        input_pkl: dual view的完整PKL文件
        train_seqs: baseline中的训练序列ID集合
        val_seqs: baseline中的验证序列ID集合
    
    Returns:
        train_list, val_list: 分割后的数据列表
    """
    print(f"\n📂 加载dual view数据: {input_pkl}")
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"   Total samples: {len(data_list)}")
    
    # 按照baseline的分割来分割dual view
    train_list = []
    val_list = []
    unmatched = 0
    
    for item in data_list:
        # 从pov_img_path提取序列ID
        seq_id = parse_sequence_id(item['pov_img_path'])
        
        if seq_id in train_seqs:
            train_list.append(item)
        elif seq_id in val_seqs:
            val_list.append(item)
        else:
            unmatched += 1
    
    print(f"\n📊 分割结果:")
    print(f"   Train: {len(train_list)} samples ({len(train_list)/len(data_list)*100:.1f}%)")
    print(f"   Val:   {len(val_list)} samples ({len(val_list)/len(data_list)*100:.1f}%)")
    if unmatched > 0:
        print(f"   ⚠️  Unmatched: {unmatched} samples")
    
    return train_list, val_list


def split_dataset_by_sequences(input_pkl, output_dir, train_ratio=0.9, seed=42, filter_clean=False):
    """
    直接按序列分割dual view数据集（不依赖baseline）
    
    Args:
        input_pkl: dual view的完整PKL文件
        output_dir: 输出目录
        train_ratio: 训练集比例
        seed: 随机种子
        filter_clean: 是否只保留所有关节都可见的干净数据
    """
    print("=" * 80)
    print("🔀 BEDLAM Dual-View数据集分割（按序列随机分割）")
    print("=" * 80)
    
    # 按序列分割
    train_list, val_list = split_dual_view_by_sequences(
        input_pkl, train_ratio, seed
    )
    
    # ⭐ Optional: Filter clean data
    if filter_clean:
        print("\n🧹 Filtering Train Set:")
        train_list = filter_clean_data(train_list)
        print("\n🧹 Filtering Val Set:")
        val_list = filter_clean_data(val_list)
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, 'train.pkl')
    val_path = os.path.join(output_dir, 'val.pkl')
    train_debug_path = os.path.join(output_dir, 'train_debug.pkl')
    
    train_data = {'data_list': train_list}
    val_data = {'data_list': val_list}
    
    # ⭐ 额外生成train_debug.pkl（前3000个样本用于快速debug）
    debug_size = min(3000, len(train_list))
    train_debug_data = {'data_list': train_list[:debug_size]}
    
    print(f"\n💾 保存分割结果...")
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"   ✅ Train: {train_path} ({os.path.getsize(train_path) / 1024 / 1024:.2f} MB, {len(train_list)} samples)")
    
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    print(f"   ✅ Val:   {val_path} ({os.path.getsize(val_path) / 1024 / 1024:.2f} MB, {len(val_list)} samples)")
    
    with open(train_debug_path, 'wb') as f:
        pickle.dump(train_debug_data, f)
    print(f"   ✅ Train (Debug): {train_debug_path} ({os.path.getsize(train_debug_path) / 1024 / 1024:.2f} MB, {debug_size} samples)")
    print(f"      → 用于快速debug，约 {debug_size // 32} iterations/epoch (batch_size=32)")
    
    print("\n" + "=" * 80)
    print("✅ 数据集分割完成！")
    print("=" * 80)


def split_dataset_by_baseline(input_pkl, baseline_train_pkl, baseline_val_pkl, output_dir, filter_clean=False):
    """
    按照baseline的分割方式分割dual view数据集
    
    Args:
        input_pkl: dual view的完整PKL文件
        baseline_train_pkl: baseline的train.pkl路径
        baseline_val_pkl: baseline的val.pkl路径
        output_dir: 输出目录
        filter_clean: 是否只保留所有关节都可见的干净数据
    """
    print("=" * 80)
    print("🔀 BEDLAM Dual-View数据集分割（按照Baseline对齐）")
    print("=" * 80)
    
    # 提取baseline的序列分割
    train_seqs, val_seqs = extract_train_sequences_from_baseline(
        baseline_train_pkl, baseline_val_pkl
    )
    
    # 按baseline分割dual view
    train_list, val_list = split_dual_view_by_baseline(
        input_pkl, train_seqs, val_seqs
    )
    
    # ⭐ Optional: Filter clean data
    if filter_clean:
        print("\n🧹 Filtering Train Set:")
        train_list = filter_clean_data(train_list)
        print("\n🧹 Filtering Val Set:")
        val_list = filter_clean_data(val_list)
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, 'train.pkl')
    val_path = os.path.join(output_dir, 'val.pkl')
    train_debug_path = os.path.join(output_dir, 'train_debug.pkl')
    
    train_data = {'data_list': train_list}
    val_data = {'data_list': val_list}
    
    # ⭐ 额外生成train_debug.pkl（前3000个样本用于快速debug）
    debug_size = min(3000, len(train_list))
    train_debug_data = {'data_list': train_list[:debug_size]}
    
    print(f"\n💾 保存分割结果...")
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"   ✅ Train: {train_path} ({os.path.getsize(train_path) / 1024 / 1024:.2f} MB, {len(train_list)} samples)")
    
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    print(f"   ✅ Val:   {val_path} ({os.path.getsize(val_path) / 1024 / 1024:.2f} MB, {len(val_list)} samples)")
    
    with open(train_debug_path, 'wb') as f:
        pickle.dump(train_debug_data, f)
    print(f"   ✅ Train (Debug): {train_debug_path} ({os.path.getsize(train_debug_path) / 1024 / 1024:.2f} MB, {debug_size} samples)")
    print(f"      → 用于快速debug，约 {debug_size // 32} iterations/epoch (batch_size=32)")
    
    print("\n" + "=" * 80)
    print("✅ 数据集分割完成！")
    print("=" * 80)


def filter_clean_data(data_list):
    """
    Filter data to keep only frames where all RELEVANT joints are visible in both views.
    
    Criteria:
    1. 3rd View: All 55 joints must be visible (>= 0).
    2. Ego View: All joints EXCEPT Head/Face must be visible.
       - Ignore indices: 15 (Head), 22 (Jaw), 23 (L_Eye), 24 (R_Eye)
       - These are naturally invisible in Ego view (camera on head).
    
    Args:
        data_list: List of data items
        
    Returns:
        clean_list: Filtered list of data items
    """
    print(f"\n🧹 Filtering for clean data...")
    print(f"   Criteria: 3rd View (All 55 visible) AND Ego View (Body+Hands visible, ignore Head/Face)")
    
    clean_list = []
    total = len(data_list)
    
    # Indices to ignore in Ego view: 15 (Head), 22 (Jaw), 23 (L_Eye), 24 (R_Eye)
    ego_ignore_indices = [15, 22, 23, 24]
    ego_check_indices = [i for i in range(55) if i not in ego_ignore_indices]
    
    for item in data_list:
        # 1. Check 3rd view (Strict: All 55 must be visible)
        j2d_3rd = item.get('joints_2d_3rd')
        if j2d_3rd is None:
            continue
        
        if np.any(j2d_3rd < 0):
            continue

        # 2. Check Ego view (Relaxed: Ignore Head/Face)
        j2d_ego = item.get('joints_2d_ego')
        if j2d_ego is None:
            continue
        
        # Check only relevant joints
        j2d_ego_subset = j2d_ego[ego_check_indices]
        if np.any(j2d_ego_subset < 0):
            continue
            
        clean_list.append(item)
        
    removed = total - len(clean_list)
    print(f"   Original: {total}")
    print(f"   Clean:    {len(clean_list)}")
    print(f"   Removed:  {removed} ({removed/total*100:.1f}%)")
    
    return clean_list


def main():
    parser = argparse.ArgumentParser(
        description='Split BEDLAM dual-view dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 模式1：基于baseline分割（对齐baseline的train/val）
  python split_bedlam_dual_dataset.py \\
      --input_pkl data.pkl \\
      --baseline_train_pkl baseline/train.pkl \\
      --baseline_val_pkl baseline/val.pkl \\
      --output_dir output/

  # 模式2：直接按序列分割
  python split_bedlam_dual_dataset.py \\
      --input_pkl data.pkl \\
      --output_dir output/ \\
      --train_ratio 0.9 \\
      --seed 42
        """
    )
    parser.add_argument('--input_pkl', type=str, required=True,
                        help='Input dual-view PKL file (all data)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for split files')
    
    # 可选参数（用于baseline模式）
    parser.add_argument('--baseline_train_pkl', type=str, default=None,
                        help='Baseline train.pkl for reference splitting (optional)')
    parser.add_argument('--baseline_val_pkl', type=str, default=None,
                        help='Baseline val.pkl for reference splitting (optional)')
    
    # 可选参数（用于直接分割模式）
    parser.add_argument('--train_ratio', type=float, default=0.9,
                        help='Training set ratio for direct split (default: 0.9)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for direct split (default: 42)')
    
    # ⭐ New argument
    parser.add_argument('--filter_clean', action='store_true',
                        help='Filter out frames where not all joints are visible in both views')
    
    args = parser.parse_args()
    
    # 判断使用哪种模式
    if args.baseline_train_pkl and args.baseline_val_pkl:
        # 模式1：基于baseline分割
        print("\n🎯 使用模式1：基于baseline分割\n")
        split_dataset_by_baseline(
            args.input_pkl,
            args.baseline_train_pkl,
            args.baseline_val_pkl,
            args.output_dir,
            filter_clean=args.filter_clean
        )
    else:
        # 模式2：直接按序列分割
        if args.baseline_train_pkl or args.baseline_val_pkl:
            print("\n⚠️  警告：需要同时提供--baseline_train_pkl和--baseline_val_pkl")
            print("    将使用模式2：直接按序列分割\n")
        else:
            print("\n🎯 使用模式2：直接按序列分割\n")
        
        split_dataset_by_sequences(
            args.input_pkl,
            args.output_dir,
            args.train_ratio,
            args.seed,
            filter_clean=args.filter_clean
        )


if __name__ == '__main__':
    main()
