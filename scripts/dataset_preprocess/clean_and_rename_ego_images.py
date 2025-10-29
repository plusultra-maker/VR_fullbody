"""
清理和重命名自我中心视角(ego)图片

功能：
1. 删除负帧数的图片（如 seq_000131_frame_-0010_equirectangular_fisheye_FOV.png）
2. 重命名剩余图片，简化文件名
   从: seq_000131_frame_0011_equirectangular_fisheye_FOV.png
   到: seq_000131_frame_0011_ego.png

适用场景：所有图片在同一个文件夹下，没有子文件夹
"""

import os
import glob
import argparse
import re
from pathlib import Path
from tqdm import tqdm


def is_negative_frame(filename):
    """
    判断文件名是否包含负帧数
    
    Examples:
        seq_000131_frame_-0010_equirectangular_fisheye_FOV.png -> True
        seq_000131_frame_0011_equirectangular_fisheye_FOV.png -> False
    """
    # 使用正则表达式匹配 frame_-数字 模式
    pattern = r'frame_-\d+'
    return bool(re.search(pattern, filename))


def extract_new_filename(old_filename):
    """
    从旧文件名提取新文件名
    
    Args:
        old_filename: 如 "seq_000131_frame_0011_equirectangular_fisheye_FOV.png"
    
    Returns:
        new_filename: 如 "seq_000131_frame_0011_ego.png"
    """
    # 使用正则表达式匹配: seq_XXXXXX_frame_YYYY_其他内容.扩展名
    pattern = r'(seq_\d+_frame_\d+)_.*\.(\w+)$'
    match = re.match(pattern, old_filename)
    
    if match:
        prefix = match.group(1)  # seq_000131_frame_0011
        ext = match.group(2)      # png
        return f"{prefix}_ego.{ext}"
    else:
        # 如果不匹配预期格式，返回原文件名
        print(f"⚠️  Warning: Unexpected filename format: {old_filename}")
        return old_filename


def process_images(root_dir, dry_run=False):
    """
    处理图片：删除负帧数，重命名其他图片
    
    Args:
        root_dir: 图片所在目录，如 ~/images/gendered_0_499/image_part1_0_499_pov
        dry_run: 如果为True，只显示操作但不实际执行
    """
    root_dir = os.path.expanduser(root_dir)
    
    if not os.path.exists(root_dir):
        print(f"❌ Error: Directory not found: {root_dir}")
        return
    
    print("=" * 80)
    print("🎯 自我中心视角图片清理和重命名脚本")
    print("=" * 80)
    print(f"📂 Target directory: {root_dir}")
    print(f"🔍 Mode: {'DRY RUN (no changes will be made)' if dry_run else 'EXECUTION MODE'}")
    print()
    
    # 获取所有图片文件
    img_files = sorted(glob.glob(os.path.join(root_dir, '*.png')) + 
                      glob.glob(os.path.join(root_dir, '*.jpg')))
    
    if not img_files:
        print(f"⚠️  No image files found in {root_dir}")
        return
    
    print(f"📊 Found {len(img_files)} image files")
    print()
    
    # 统计信息
    negative_files = []
    rename_operations = []
    
    # 第一步：识别需要删除和重命名的文件
    print("🔍 Analyzing files...")
    for img_path in tqdm(img_files, desc="Scanning"):
        filename = os.path.basename(img_path)
        
        if is_negative_frame(filename):
            # 需要删除
            negative_files.append(img_path)
        else:
            # 需要重命名
            new_filename = extract_new_filename(filename)
            if new_filename != filename:
                new_path = os.path.join(root_dir, new_filename)
                rename_operations.append((img_path, new_path))
    
    # 显示统计信息
    print()
    print("=" * 80)
    print("📊 Analysis Results")
    print("=" * 80)
    print(f"Total files: {len(img_files)}")
    print(f"Files to delete (negative frames): {len(negative_files)}")
    print(f"Files to rename: {len(rename_operations)}")
    print(f"Files unchanged: {len(img_files) - len(negative_files) - len(rename_operations)}")
    print()
    
    # 显示示例
    if negative_files:
        print("🗑️  Sample files to DELETE:")
        for i, f in enumerate(negative_files[:5], 1):
            print(f"  {i}. {os.path.basename(f)}")
        if len(negative_files) > 5:
            print(f"  ... and {len(negative_files) - 5} more")
        print()
    
    if rename_operations:
        print("✏️  Sample RENAME operations:")
        for i, (old_path, new_path) in enumerate(rename_operations[:5], 1):
            print(f"  {i}. {os.path.basename(old_path)}")
            print(f"     -> {os.path.basename(new_path)}")
        if len(rename_operations) > 5:
            print(f"  ... and {len(rename_operations) - 5} more")
        print()
    
    if dry_run:
        print("=" * 80)
        print("ℹ️  DRY RUN - No changes were made")
        print("   To execute these operations, run without --dry-run flag")
        print("=" * 80)
        return
    
    # 执行操作
    print("=" * 80)
    print("🚀 Executing operations...")
    print("=" * 80)
    print()
    
    # 第二步：删除负帧数文件
    deleted_count = 0
    if negative_files:
        print(f"🗑️  Deleting {len(negative_files)} negative frame files...")
        for img_path in tqdm(negative_files, desc="Deleting"):
            try:
                os.remove(img_path)
                deleted_count += 1
            except Exception as e:
                print(f"\n❌ Error deleting {img_path}: {e}")
        print(f"   ✅ Deleted {deleted_count} files")
        print()
    
    # 第三步：重命名文件
    renamed_count = 0
    if rename_operations:
        print(f"✏️  Renaming {len(rename_operations)} files...")
        for old_path, new_path in tqdm(rename_operations, desc="Renaming"):
            try:
                # 检查目标文件是否已存在
                if os.path.exists(new_path):
                    print(f"\n⚠️  Warning: Target file already exists: {new_path}")
                    print(f"   Skipping: {old_path}")
                    continue
                
                os.rename(old_path, new_path)
                renamed_count += 1
            except Exception as e:
                print(f"\n❌ Error renaming {old_path}: {e}")
        print(f"   ✅ Renamed {renamed_count} files")
        print()
    
    # 最终统计
    print("=" * 80)
    print("✅ Operation Complete!")
    print("=" * 80)
    print(f"Files deleted: {deleted_count}")
    print(f"Files renamed: {renamed_count}")
    print(f"Remaining files: {len(img_files) - deleted_count}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Clean and rename ego-centric view images'
    )
    
    parser.add_argument(
        '--root_dir', 
        type=str, 
        default='~/images/gendered_0_499/image_part1_0_499_pov',
        help='Directory containing image files (default: ~/images/gendered_0_499/image_part1_0_499_pov)'
    )
    
    parser.add_argument(
        '--dry-run', 
        action='store_true',
        help='Show what would be done without actually making changes'
    )
    
    args = parser.parse_args()
    
    # 确认操作（除非是dry run）
    if not args.dry_run:
        print("⚠️  WARNING: This will:")
        print("   1. DELETE files with negative frame numbers")
        print("   2. RENAME remaining files to simplified format")
        print(f"   Target directory: {args.root_dir}")
        print()
        response = input("Are you sure you want to continue? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("❌ Operation cancelled")
            return
        print()
    
    process_images(args.root_dir, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
