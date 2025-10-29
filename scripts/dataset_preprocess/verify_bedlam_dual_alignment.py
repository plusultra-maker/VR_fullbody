"""
验证BEDLAM双视角数据的图像-SMPLX参数对齐

目的：检查图像帧号和NPZ文件中的帧索引是否正确对应

步骤：
1. 从dual view数据集中随机选取2个序列
2. 每个序列随机选择5帧
3. 复制双视角图像（POV和3rd person）到验证文件夹
4. 复制对应的NPZ文件
5. 生成帧号对应关系的说明文件
"""

import os
import sys
import glob
import shutil
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def parse_filename(filename):
    """
    解析BEDLAM图像文件名
    
    Args:
        filename: 'seq_000112_frame_0053_ego.png' or 'seq_000112_frame_0053_3rd.png'
    
    Returns:
        seq_id: '000112'
        frame_id: 53 (整数)
        view_type: 'ego' or '3rd'
    """
    basename = os.path.splitext(filename)[0]
    parts = basename.split('_')
    
    if len(parts) >= 4 and parts[0] == 'seq' and parts[2] == 'frame':
        seq_id = parts[1]
        frame_id = int(parts[3])
        view_type = parts[4] if len(parts) > 4 else 'unknown'
        return seq_id, frame_id, view_type
    else:
        raise ValueError(f"Cannot parse filename: {filename}")


def scan_dual_view_sequences(pov_dir, third_dir):
    """
    扫描双视角图像，按序列组织
    
    Returns:
        dict: {
            'seq_000112': {
                'pov': {'0053': 'seq_000112_frame_0053_ego.png', ...},
                '3rd': {'0053': 'seq_000112_frame_0053_3rd.png', ...}
            },
            ...
        }
    """
    print("🔍 扫描双视角图像...")
    
    sequences = defaultdict(lambda: {'pov': {}, '3rd': {}})
    
    # 扫描POV图像
    pov_files = sorted(glob.glob(os.path.join(pov_dir, '*_ego.png')))
    print(f"   POV图像数量: {len(pov_files)}")
    
    for img_path in pov_files:
        filename = os.path.basename(img_path)
        try:
            seq_id, frame_id, view_type = parse_filename(filename)
            sequences[seq_id]['pov'][frame_id] = filename
        except ValueError:
            continue
    
    # 扫描3rd person图像
    third_files = sorted(glob.glob(os.path.join(third_dir, '*_3rd.png')))
    print(f"   3rd person图像数量: {len(third_files)}")
    
    for img_path in third_files:
        filename = os.path.basename(img_path)
        try:
            seq_id, frame_id, view_type = parse_filename(filename)
            sequences[seq_id]['3rd'][frame_id] = filename
        except ValueError:
            continue
    
    # 只保留同时有双视角的序列
    valid_sequences = {}
    for seq_id, views in sequences.items():
        if len(views['pov']) > 0 and len(views['3rd']) > 0:
            # 找到两个视角都有的帧
            common_frames = set(views['pov'].keys()) & set(views['3rd'].keys())
            if len(common_frames) >= 5:  # 至少有5帧可用
                valid_sequences[seq_id] = {
                    'pov': views['pov'],
                    '3rd': views['3rd'],
                    'common_frames': sorted(list(common_frames))
                }
    
    print(f"   有效序列数量: {len(valid_sequences)} (双视角都有至少5帧)")
    
    return valid_sequences


def load_npz_info(npz_path):
    """
    加载NPZ文件基本信息（不加载完整数据）
    
    Returns:
        dict: {
            'n_frames': int,
            'gender': str,
            'fps': float
        }
    """
    npz_data = np.load(npz_path, allow_pickle=True)
    
    poses = npz_data['poses'].item() if npz_data['poses'].shape == () else npz_data['poses']
    gender = npz_data['gender'].item() if isinstance(npz_data['gender'], np.ndarray) else npz_data['gender']
    
    if isinstance(poses, list):
        poses = np.array(poses)
    
    fps = npz_data.get('mocap_frame_rate', 30)
    if isinstance(fps, np.ndarray):
        fps = fps.item()
    
    return {
        'n_frames': len(poses),
        'gender': gender,
        'fps': fps
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='验证BEDLAM dual view数据对齐')
    parser.add_argument('--pov_dir', default='data/bedlam_dual/images_pov',
                       help='POV图像目录')
    parser.add_argument('--third_dir', default='data/bedlam_dual/images_3rd',
                       help='3rd person图像目录')
    parser.add_argument('--npz_dir', default='/home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz',
                       help='SMPLX NPZ文件目录')
    parser.add_argument('--output_dir', default='verification_samples',
                       help='输出验证样本的目录')
    parser.add_argument('--n_sequences', type=int, default=2,
                       help='随机选择的序列数量')
    parser.add_argument('--n_frames', type=int, default=5,
                       help='每个序列随机选择的帧数')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 80)
    print("🔬 BEDLAM Dual View 数据对齐验证")
    print("=" * 80)
    
    # 1. 扫描双视角序列
    sequences = scan_dual_view_sequences(args.pov_dir, args.third_dir)
    
    if len(sequences) < args.n_sequences:
        print(f"❌ 错误: 只找到 {len(sequences)} 个有效序列，少于要求的 {args.n_sequences} 个")
        return
    
    # 2. 随机选择序列
    seq_ids = list(sequences.keys())
    selected_seq_ids = random.sample(seq_ids, args.n_sequences)
    
    print(f"\n📋 随机选择的序列: {selected_seq_ids}")
    
    # 3. 为每个序列创建验证样本
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 创建README文件
    readme_path = os.path.join(args.output_dir, 'README.md')
    readme_content = []
    readme_content.append("# BEDLAM Dual View 数据对齐验证样本\n")
    readme_content.append(f"生成时间: {Path(__file__).name}\n")
    readme_content.append(f"随机种子: {args.seed}\n\n")
    readme_content.append("## 验证目的\n")
    readme_content.append("检查图像文件名中的帧号（frame_XXXX）是否与NPZ文件中的帧索引正确对应。\n\n")
    readme_content.append("## 如何验证\n")
    readme_content.append("1. 在Blender中导入NPZ文件中的SMPLX参数\n")
    readme_content.append("2. 跳转到对应的帧索引（见下表）\n")
    readme_content.append("3. 对比Blender中的人体姿态与图像中的姿态是否一致\n")
    readme_content.append("4. 检查POV和3rd视角是否显示同一帧的人体\n\n")
    readme_content.append("## 数据对应关系\n\n")
    
    for seq_id in selected_seq_ids:
        seq_data = sequences[seq_id]
        common_frames = seq_data['common_frames']
        
        # 随机选择帧
        if len(common_frames) < args.n_frames:
            selected_frames = common_frames
        else:
            selected_frames = sorted(random.sample(common_frames, args.n_frames))
        
        print(f"\n📁 序列 {seq_id}:")
        print(f"   总帧数（双视角）: {len(common_frames)}")
        print(f"   选择的帧: {selected_frames}")
        
        # 创建序列目录
        seq_dir = os.path.join(args.output_dir, f'seq_{seq_id}')
        os.makedirs(seq_dir, exist_ok=True)
        os.makedirs(os.path.join(seq_dir, 'images_pov'), exist_ok=True)
        os.makedirs(os.path.join(seq_dir, 'images_3rd'), exist_ok=True)
        
        # 复制NPZ文件
        npz_filename = f'seq_{seq_id}.npz'
        npz_src = os.path.join(args.npz_dir, npz_filename)
        npz_dst = os.path.join(seq_dir, npz_filename)
        
        if os.path.exists(npz_src):
            shutil.copy2(npz_src, npz_dst)
            print(f"   ✅ 复制NPZ: {npz_filename}")
            
            # 读取NPZ信息
            npz_info = load_npz_info(npz_src)
            print(f"      - NPZ总帧数: {npz_info['n_frames']}")
            print(f"      - Gender: {npz_info['gender']}")
            print(f"      - FPS: {npz_info['fps']}")
        else:
            print(f"   ❌ NPZ文件不存在: {npz_src}")
            continue
        
        # 添加到README
        readme_content.append(f"### 序列 {seq_id}\n\n")
        readme_content.append(f"- **NPZ文件**: `seq_{seq_id}/seq_{seq_id}.npz`\n")
        readme_content.append(f"- **NPZ总帧数**: {npz_info['n_frames']}\n")
        readme_content.append(f"- **Gender**: {npz_info['gender']}\n")
        readme_content.append(f"- **FPS**: {npz_info['fps']}\n\n")
        readme_content.append("| 帧索引 | POV图像 | 3rd图像 | 说明 |\n")
        readme_content.append("|--------|---------|---------|------|\n")
        
        # 复制图像文件
        for frame_id in selected_frames:
            # POV图像
            pov_filename = seq_data['pov'][frame_id]
            pov_src = os.path.join(args.pov_dir, pov_filename)
            pov_dst = os.path.join(seq_dir, 'images_pov', pov_filename)
            
            if os.path.exists(pov_src):
                shutil.copy2(pov_src, pov_dst)
                print(f"   📷 POV [{frame_id:04d}]: {pov_filename}")
            
            # 3rd person图像
            third_filename = seq_data['3rd'][frame_id]
            third_src = os.path.join(args.third_dir, third_filename)
            third_dst = os.path.join(seq_dir, 'images_3rd', third_filename)
            
            if os.path.exists(third_src):
                shutil.copy2(third_src, third_dst)
                print(f"   🎥 3rd [{frame_id:04d}]: {third_filename}")
            
            # 添加到README表格
            readme_content.append(
                f"| **{frame_id}** | `images_pov/{pov_filename}` | "
                f"`images_3rd/{third_filename}` | "
                f"在Blender中加载NPZ，跳转到第{frame_id}帧 |\n"
            )
        
        readme_content.append("\n")
        
        # 创建序列级别的说明文件
        seq_readme = os.path.join(seq_dir, 'FRAMES.txt')
        with open(seq_readme, 'w', encoding='utf-8') as f:
            f.write(f"序列: seq_{seq_id}\n")
            f.write(f"NPZ文件: seq_{seq_id}.npz\n")
            f.write(f"NPZ总帧数: {npz_info['n_frames']}\n")
            f.write(f"Gender: {npz_info['gender']}\n")
            f.write(f"FPS: {npz_info['fps']}\n\n")
            f.write("选择的验证帧:\n")
            f.write("=" * 60 + "\n")
            for frame_id in selected_frames:
                f.write(f"\n帧索引: {frame_id}\n")
                f.write(f"  POV图像: images_pov/{seq_data['pov'][frame_id]}\n")
                f.write(f"  3rd图像: images_3rd/{seq_data['3rd'][frame_id]}\n")
                f.write(f"  Blender验证: 加载NPZ后跳转到第 {frame_id} 帧\n")
    
    # 写入总README
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.writelines(readme_content)
    
    print("\n" + "=" * 80)
    print(f"✅ 验证样本已生成到: {args.output_dir}")
    print(f"📖 请查看: {readme_path}")
    print("\n💡 下一步:")
    print("   1. 打开Blender")
    print("   2. 导入NPZ文件中的SMPLX参数")
    print("   3. 根据README.md中的表格，跳转到对应帧索引")
    print("   4. 对比Blender中的姿态与图像是否一致")
    print("   5. 特别注意检查POV和3rd视角是否显示同一个姿态")
    print("=" * 80)


if __name__ == '__main__':
    main()
