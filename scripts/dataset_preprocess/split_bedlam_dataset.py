"""
分割BEDLAM数据集为训练集和验证集

功能：
- 从完整的PKL文件中分割出train和val子集
- 默认分割比例：90% train, 10% val
- 保持序列的完整性（同一序列的帧在同一个集合中）

用法：
python scripts/dataset_preprocess/split_bedlam_dataset.py \
    --input_pkl data/my_bedlam_ego/annotations/bedlam_train_full.pkl \
    --output_dir data/my_bedlam_ego/annotations \
    --train_ratio 0.9 \
    --seed 42
"""

import argparse
import pickle
import numpy as np
from pathlib import Path
from collections import defaultdict


def parse_sequence_id(img_path):
    """从图像路径中提取序列ID
    
    Args:
        img_path: 如 'seq_000112_frame_0053_ego.png'
    
    Returns:
        seq_id: 如 '000112'
    """
    # 提取文件名（去掉可能的路径）
    filename = Path(img_path).name
    
    # 解析: seq_XXXXXX_frame_YYYY_ego.png
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == 'seq':
        return parts[1]
    else:
        raise ValueError(f"Cannot parse sequence ID from: {img_path}")


def split_by_sequences(data_list, train_ratio=0.9, seed=42):
    """按序列分割数据集
    
    Args:
        data_list: 完整的数据列表
        train_ratio: 训练集比例
        seed: 随机种子
    
    Returns:
        train_list, val_list: 分割后的训练集和验证集
    """
    print("\n🔍 分析数据集结构...")
    
    # 按序列ID组织数据
    sequences = defaultdict(list)
    for idx, item in enumerate(data_list):
        img_path = item['img_path']
        seq_id = parse_sequence_id(img_path)
        sequences[seq_id].append(idx)
    
    print(f"   总样本数: {len(data_list)}")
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
    print(f"   训练集: {len(train_indices)} 帧 ({len(train_indices)/total_frames*100:.1f}%)")
    print(f"   验证集: {len(val_indices)} 帧 ({len(val_indices)/total_frames*100:.1f}%)")
    
    # 提取对应的数据
    train_list = [data_list[i] for i in train_indices]
    val_list = [data_list[i] for i in val_indices]
    
    return train_list, val_list


def split_randomly(data_list, train_ratio=0.9, seed=42):
    """随机分割数据集（不考虑序列）
    
    Args:
        data_list: 完整的数据列表
        train_ratio: 训练集比例
        seed: 随机种子
    
    Returns:
        train_list, val_list: 分割后的训练集和验证集
    """
    print("\n🔍 随机分割数据集...")
    
    total_samples = len(data_list)
    train_size = int(total_samples * train_ratio)
    
    # 随机打乱索引
    np.random.seed(seed)
    indices = np.random.permutation(total_samples)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    print(f"\n📊 分割结果:")
    print(f"   训练集: {len(train_indices)} 帧 ({len(train_indices)/total_samples*100:.1f}%)")
    print(f"   验证集: {len(val_indices)} 帧 ({len(val_indices)/total_samples*100:.1f}%)")
    
    # 提取对应的数据
    train_list = [data_list[i] for i in train_indices]
    val_list = [data_list[i] for i in val_indices]
    
    return train_list, val_list


def main(args):
    """主函数"""
    print("=" * 80)
    print("🔪 BEDLAM数据集分割")
    print("=" * 80)
    
    # 加载完整数据集
    print(f"\n📂 加载数据集: {args.input_pkl}")
    with open(args.input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    elif isinstance(data, list):
        data_list = data
    else:
        raise ValueError(f"Unknown PKL format")
    
    print(f"✅ 加载完成: {len(data_list)} 样本")
    
    # 分割数据集
    if args.split_by_sequence:
        train_list, val_list = split_by_sequences(
            data_list, 
            train_ratio=args.train_ratio, 
            seed=args.seed
        )
    else:
        train_list, val_list = split_randomly(
            data_list, 
            train_ratio=args.train_ratio, 
            seed=args.seed
        )
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存训练集
    train_path = output_dir / 'train.pkl'
    print(f"\n💾 保存训练集: {train_path}")
    with open(train_path, 'wb') as f:
        pickle.dump({'data_list': train_list}, f)
    print(f"   ✅ 已保存 {len(train_list)} 个样本")
    
    # 保存验证集
    val_path = output_dir / 'val.pkl'
    print(f"\n💾 保存验证集: {val_path}")
    with open(val_path, 'wb') as f:
        pickle.dump({'data_list': val_list}, f)
    print(f"   ✅ 已保存 {len(val_list)} 个样本")
    
    print("\n" + "=" * 80)
    print("✅ 数据集分割完成！")
    print("=" * 80)
    
    # 打印第一个样本的信息（用于验证）
    print(f"\n📋 训练集第一个样本:")
    sample = train_list[0]
    print(f"   img_path: {sample['img_path']}")
    print(f"   mo2cap2_joints shape: {sample['mo2cap2_local_joints'].shape}")
    print(f"   renderpeople_joints shape: {sample['renderpeople_local_joints'].shape}")
    
    print(f"\n📋 验证集第一个样本:")
    sample = val_list[0]
    print(f"   img_path: {sample['img_path']}")
    print(f"   mo2cap2_joints shape: {sample['mo2cap2_local_joints'].shape}")
    print(f"   renderpeople_joints shape: {sample['renderpeople_local_joints'].shape}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split BEDLAM dataset into train and val')
    
    parser.add_argument('--input_pkl', type=str, required=True,
                       help='Input full PKL file path')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for train.pkl and val.pkl')
    parser.add_argument('--train_ratio', type=float, default=0.9,
                       help='Training set ratio (default: 0.9)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--split_by_sequence', action='store_true',
                       help='Split by sequence (keep sequence integrity)')
    
    args = parser.parse_args()
    
    main(args)
