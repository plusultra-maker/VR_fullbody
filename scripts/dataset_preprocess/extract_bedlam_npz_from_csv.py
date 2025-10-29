"""
从CSV文件中提取BEDLAM序列信息，并复制对应的npz文件

功能：
1. 解析CSV文件，提取每个序列的信息（sequence_name和body信息）
2. 根据body信息（如female_32_us_1683_0011）拆分为body_name和seq_number
3. 在ground_truth文件夹中查找对应的motion_seq.npz文件
4. 将文件复制并重命名到目标文件夹

CSV格式示例：
1,Group,None,0.0,0.0,100.0,0.0,0.0,0.0,sequence_name=seq_000000;frames=237;camera_hfov=65.470451
2,Body,female_32_us_1683_0011,360.4442845149013,-54.265868583875346,0.0,102.26586890204625,0.0,0.0,start_frame=1;texture_body=skin_f_seasian_03_ALB

提取信息：
- sequence_name: seq_000000
- body: female_32_us_1683_0011
  -> body_name: female_32_us_1683
  -> seq_number: 0011

源文件路径：
~/images/gendered_0_499/gendered_ground_truth/female_32_us_1683/moving_body_para/0011/motion_seq.npz

目标文件路径：
~/images/gendered_0_499/image_part1_0_499_gt_npz/seq_000000.npz
"""

import os
import csv
import shutil
import argparse
import re
from pathlib import Path
from tqdm import tqdm


def parse_csv_line(line_dict):
    """
    解析CSV的一行，提取关键信息
    
    Args:
        line_dict: CSV行的字典
    
    Returns:
        dict with keys: 'type', 'sequence_name', 'body_name', 'seq_number'
        or None if not applicable
    """
    line_type = line_dict.get('Type', '')
    
    if line_type == 'Group':
        # 解析sequence_name
        comment = line_dict.get('Comment', '')
        match = re.search(r'sequence_name=([^;]+)', comment)
        if match:
            sequence_name = match.group(1)
            return {
                'type': 'Group',
                'sequence_name': sequence_name
            }
    
    elif line_type == 'Body':
        # 解析body信息
        body_full = line_dict.get('Body', '')
        # 格式: female_32_us_1683_0011
        # 需要拆分为: female_32_us_1683 和 0011
        
        # 使用正则表达式匹配最后的4位数字
        match = re.match(r'(.+)_(\d{4})$', body_full)
        if match:
            body_name = match.group(1)  # female_32_us_1683
            seq_number = match.group(2)  # 0011
            return {
                'type': 'Body',
                'body_name': body_name,
                'seq_number': seq_number
            }
    
    return None


def extract_sequences_from_csv(csv_path, max_sequences=500):
    """
    从CSV文件中提取序列信息
    
    Args:
        csv_path: CSV文件路径
        max_sequences: 最多提取多少个序列（默认500，即0-499）
    
    Returns:
        list of dicts, each containing:
        {
            'sequence_name': 'seq_000000',
            'body_name': 'female_32_us_1683',
            'seq_number': '0011'
        }
    """
    sequences = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        current_group = None
        
        for row in reader:
            parsed = parse_csv_line(row)
            
            if parsed is None:
                continue
            
            if parsed['type'] == 'Group':
                current_group = parsed['sequence_name']
            
            elif parsed['type'] == 'Body' and current_group is not None:
                sequences.append({
                    'sequence_name': current_group,
                    'body_name': parsed['body_name'],
                    'seq_number': parsed['seq_number']
                })
                current_group = None  # 重置，等待下一个Group
                
                # 检查是否已达到最大数量
                if len(sequences) >= max_sequences:
                    break
    
    return sequences


def find_and_copy_npz(sequence_info, ground_truth_dir, output_dir, dry_run=False):
    """
    查找并复制npz文件
    
    Args:
        sequence_info: dict with 'sequence_name', 'body_name', 'seq_number'
        ground_truth_dir: ground truth根目录
        output_dir: 输出目录
        dry_run: 是否只是预览
    
    Returns:
        tuple: (success: bool, message: str)
    """
    sequence_name = sequence_info['sequence_name']
    body_name = sequence_info['body_name']
    seq_number = sequence_info['seq_number']
    
    # 构建源文件路径
    source_path = os.path.join(
        ground_truth_dir,
        body_name,
        'moving_body_para',
        seq_number,
        'motion_seq.npz'
    )
    
    # 构建目标文件路径
    target_filename = f"{sequence_name}.npz"
    target_path = os.path.join(output_dir, target_filename)
    
    # 检查源文件是否存在
    if not os.path.exists(source_path):
        return False, f"Source not found: {source_path}"
    
    # 如果是dry run，只返回成功信息
    if dry_run:
        return True, f"Would copy: {source_path} -> {target_path}"
    
    # 执行复制
    try:
        os.makedirs(output_dir, exist_ok=True)
        shutil.copy2(source_path, target_path)
        return True, f"Copied: {target_filename}"
    except Exception as e:
        return False, f"Error copying {sequence_name}: {e}"


def main():
    parser = argparse.ArgumentParser(
        description='Extract and rename BEDLAM npz files based on CSV sequence information'
    )
    
    parser.add_argument(
        '--csv_path',
        type=str,
        default='~/images/gendered_0_499/be_seq_part1.csv',
        help='Path to the CSV file containing sequence information'
    )
    
    parser.add_argument(
        '--ground_truth_dir',
        type=str,
        default='~/images/gendered_0_499/gendered_ground_truth',
        help='Path to the ground truth directory'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='~/images/gendered_0_499/image_part1_0_499_gt_npz',
        help='Path to the output directory for renamed npz files'
    )
    
    parser.add_argument(
        '--max_sequences',
        type=int,
        default=500,
        help='Maximum number of sequences to extract (default: 500, i.e., 0-499)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be done without actually copying files'
    )
    
    args = parser.parse_args()
    
    # 展开路径中的 ~
    csv_path = os.path.expanduser(args.csv_path)
    ground_truth_dir = os.path.expanduser(args.ground_truth_dir)
    output_dir = os.path.expanduser(args.output_dir)
    
    print("=" * 80)
    print("🚀 BEDLAM NPZ文件提取和重命名脚本")
    print("=" * 80)
    print(f"📄 CSV file: {csv_path}")
    print(f"📂 Ground truth dir: {ground_truth_dir}")
    print(f"📁 Output dir: {output_dir}")
    print(f"🔢 Max sequences: {args.max_sequences}")
    print(f"🔍 Mode: {'DRY RUN' if args.dry_run else 'EXECUTE'}")
    print()
    
    # 检查路径
    if not os.path.exists(csv_path):
        print(f"❌ Error: CSV file not found: {csv_path}")
        return
    
    if not os.path.exists(ground_truth_dir):
        print(f"❌ Error: Ground truth directory not found: {ground_truth_dir}")
        return
    
    # 解析CSV
    print("📖 Parsing CSV file...")
    sequences = extract_sequences_from_csv(csv_path, max_sequences=args.max_sequences)
    print(f"✅ Found {len(sequences)} sequences in CSV")
    print()
    
    # 显示前几个示例
    print("📋 First 5 sequences:")
    for i, seq in enumerate(sequences[:5], 1):
        print(f"  {i}. {seq['sequence_name']}: {seq['body_name']}_{seq['seq_number']}")
    print()
    
    if not args.dry_run:
        response = input(f"⚠️  About to copy {len(sequences)} files. Continue? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("❌ Operation cancelled")
            return
        print()
    
    # 处理每个序列
    print("🔄 Processing sequences...")
    success_count = 0
    failed_count = 0
    failed_sequences = []
    
    for seq_info in tqdm(sequences, desc="Extracting"):
        success, message = find_and_copy_npz(
            seq_info, 
            ground_truth_dir, 
            output_dir,
            dry_run=args.dry_run
        )
        
        if success:
            success_count += 1
        else:
            failed_count += 1
            failed_sequences.append({
                'sequence': seq_info['sequence_name'],
                'error': message
            })
    
    # 输出结果
    print()
    print("=" * 80)
    print("📊 Summary")
    print("=" * 80)
    print(f"Total sequences: {len(sequences)}")
    print(f"✅ Successful: {success_count}")
    print(f"❌ Failed: {failed_count}")
    print()
    
    if failed_sequences:
        print("⚠️  Failed sequences (first 10):")
        for i, fail in enumerate(failed_sequences[:10], 1):
            print(f"  {i}. {fail['sequence']}: {fail['error']}")
        if len(failed_sequences) > 10:
            print(f"  ... and {len(failed_sequences) - 10} more")
        print()
    
    if not args.dry_run:
        print(f"✅ Files saved to: {output_dir}")
    else:
        print("ℹ️  DRY RUN - No files were copied")
        print("   Run without --dry-run to execute the operation")
    
    print("=" * 80)


if __name__ == '__main__':
    main()
