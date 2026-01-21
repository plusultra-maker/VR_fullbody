#!/usr/bin/env python3
import os
import pickle
import argparse
from pathlib import Path

def extract_subset(original_subset_pkl, split_dir, output_suffix="_fullseq"):
    """
    从合并分割后的 train/val.pkl 中提取出属于某个原始子集的部分。
    """
    print(f"🔍 正在从子集参考文件读取路径: {original_subset_pkl}")
    with open(original_subset_pkl, 'rb') as f:
        subset_data = pickle.load(f)
    
    if isinstance(subset_data, dict) and 'data_list' in subset_data:
        subset_list = subset_data['data_list']
    else:
        subset_list = subset_data
        
    # 获取子集中所有 pov_img_path 的集合，作为提取标识
    subset_paths = set(item['pov_img_path'] for item in subset_list)
    print(f"   找到 {len(subset_paths)} 个唯一样本路径。")

    for split_name in ['train', 'val']:
        input_path = os.path.join(split_dir, f"{split_name}.pkl")
        output_path = os.path.join(split_dir, f"{split_name}{output_suffix}.pkl")
        
        if not os.path.exists(input_path):
            print(f"⚠️ 跳过: 找不到文件 {input_path}")
            continue

        print(f"📂 正在处理 {split_name}.pkl...")
        with open(input_path, 'rb') as f:
            full_split = pickle.load(f)
        
        full_list = full_split.get('data_list', [])
        # 过滤出存在于原始子集中的样本
        extracted_list = [item for item in full_list if item['pov_img_path'] in subset_paths]
        
        print(f"   提取到 {len(extracted_list)}/{len(full_list)} 个样本属于该子集。")
        
        # 保存
        with open(output_path, 'wb') as f:
            pickle.dump({'data_list': extracted_list}, f)
        print(f"   ✅ 已保存至: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='从合并分割的PKL中提取特定子集部分')
    parser.add_argument('--subset_pkl', type=str, required=True, help='原始子集PKL路径 (例如 rp_fullseq_...pkl)')
    parser.add_argument('--split_dir', type=str, required=True, help='包含 train.pkl 和 val.pkl 的目录')
    parser.add_argument('--suffix', type=str, default='_fullseq', help='输出文件后缀 (默认: _fullseq)')

    args = parser.parse_args()
    extract_subset(args.subset_pkl, args.split_dir, args.suffix)

if __name__ == '__main__':
    main()
