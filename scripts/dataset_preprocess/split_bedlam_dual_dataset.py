#!/usr/bin/env python3
"""
BEDLAM Dual-View数据集分割脚本

将完整的PKL文件按照baseline的分割方式进行分割
使用baseline中ego image的序列分割作为参考，确保dual view的分割与baseline一致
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


def split_dataset_by_baseline(input_pkl, baseline_train_pkl, baseline_val_pkl, output_dir):
    """
    按照baseline的分割方式分割dual view数据集
    
    Args:
        input_pkl: dual view的完整PKL文件
        baseline_train_pkl: baseline的train.pkl路径
        baseline_val_pkl: baseline的val.pkl路径
        output_dir: 输出目录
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
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, 'train.pkl')
    val_path = os.path.join(output_dir, 'val.pkl')
    
    train_data = {'data_list': train_list}
    val_data = {'data_list': val_list}
    
    print(f"\n💾 保存分割结果...")
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"   ✅ Train: {train_path} ({os.path.getsize(train_path) / 1024 / 1024:.2f} MB)")
    
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    print(f"   ✅ Val:   {val_path} ({os.path.getsize(val_path) / 1024 / 1024:.2f} MB)")
    
    print("\n" + "=" * 80)
    print("✅ 数据集分割完成！")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Split BEDLAM dual-view dataset according to baseline')
    parser.add_argument('--input_pkl', type=str, required=True,
                        help='Input dual-view PKL file (all data)')
    parser.add_argument('--baseline_train_pkl', type=str, required=True,
                        help='Baseline train.pkl for reference splitting')
    parser.add_argument('--baseline_val_pkl', type=str, required=True,
                        help='Baseline val.pkl for reference splitting')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for split files')
    
    args = parser.parse_args()
    
    split_dataset_by_baseline(
        args.input_pkl,
        args.baseline_train_pkl,
        args.baseline_val_pkl,
        args.output_dir
    )


if __name__ == '__main__':
    main()
