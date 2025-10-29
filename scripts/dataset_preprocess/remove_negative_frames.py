"""
删除BEDLAM数据集中的负帧数图片

功能：
- 遍历所有sequence文件夹
- 删除文件名中包含负数帧号的图片（如 seq_000001_-0001.png）
- 显示删除进度和统计信息
"""

import os
import glob
import argparse
from pathlib import Path
from tqdm import tqdm


def is_negative_frame(filename):
    """
    判断文件名是否包含负帧数
    
    Examples:
        seq_000001_-0001.png -> True
        seq_000001_-0123.png -> True
        seq_000001_0044.png -> False
    """
    # 提取文件名（不含扩展名）
    name = Path(filename).stem
    
    # 通常格式是: seq_XXXXXX_YYYY.png，我们要检查最后的帧号部分
    parts = name.split('_')
    if len(parts) < 3:
        return False
    
    frame_str = parts[-1]  # 最后一部分应该是帧号
    
    # 检查是否以负号开头
    return frame_str.startswith('-')


def remove_negative_frames(root_dir, dry_run=False):
    """
    删除指定目录下所有的负帧数图片
    
    Args:
        root_dir: 根目录路径，如 ~/images/gendered_0_499/0_499_3rd
        dry_run: 如果为True，只显示要删除的文件但不实际删除
    """
    root_dir = os.path.expanduser(root_dir)
    
    if not os.path.exists(root_dir):
        print(f"❌ Error: Directory not found: {root_dir}")
        return
    
    print("=" * 80)
    print("🗑️  BEDLAM负帧数图片清理脚本")
    print("=" * 80)
    print(f"📂 Root directory: {root_dir}")
    print(f"🔍 Mode: {'DRY RUN (no files will be deleted)' if dry_run else 'DELETE MODE'}")
    print()
    
    # 获取所有sequence文件夹
    seq_dirs = sorted([d for d in glob.glob(os.path.join(root_dir, 'seq_*')) 
                       if os.path.isdir(d)])
    
    if not seq_dirs:
        print(f"⚠️  No sequence folders found in {root_dir}")
        return
    
    print(f"📊 Found {len(seq_dirs)} sequence folders")
    print()
    
    total_negative_files = 0
    total_files = 0
    deleted_files = []
    
    # 遍历每个sequence文件夹
    for seq_dir in tqdm(seq_dirs, desc="Processing sequences"):
        seq_name = os.path.basename(seq_dir)
        
        # 获取该sequence下的所有图片
        img_files = glob.glob(os.path.join(seq_dir, '*.png')) + \
                   glob.glob(os.path.join(seq_dir, '*.jpg'))
        
        total_files += len(img_files)
        
        # 检查每个文件
        for img_file in img_files:
            if is_negative_frame(img_file):
                total_negative_files += 1
                deleted_files.append(img_file)
                
                if not dry_run:
                    try:
                        os.remove(img_file)
                    except Exception as e:
                        print(f"\n❌ Error deleting {img_file}: {e}")
    
    # 输出结果
    print()
    print("=" * 80)
    print("📊 Statistics")
    print("=" * 80)
    print(f"Total sequences processed: {len(seq_dirs)}")
    print(f"Total image files found: {total_files}")
    print(f"Negative frame files found: {total_negative_files}")
    print(f"Percentage: {total_negative_files/total_files*100:.2f}%" if total_files > 0 else "N/A")
    print()
    
    if dry_run:
        print("🔍 DRY RUN - Files that would be deleted:")
        for i, f in enumerate(deleted_files[:20], 1):  # 只显示前20个
            print(f"  {i}. {f}")
        if len(deleted_files) > 20:
            print(f"  ... and {len(deleted_files) - 20} more files")
        print()
        print("ℹ️  To actually delete these files, run without --dry-run flag")
    else:
        print(f"✅ Successfully deleted {total_negative_files} negative frame files")
        if deleted_files[:5]:
            print("\nSample deleted files:")
            for f in deleted_files[:5]:
                print(f"  - {os.path.basename(f)}")
    
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Remove negative frame number images from BEDLAM dataset'
    )
    
    parser.add_argument(
        '--root_dir', 
        type=str, 
        default='~/images/gendered_0_499/0_499_3rd',
        help='Root directory containing sequence folders (default: ~/images/gendered_0_499/0_499_3rd)'
    )
    
    parser.add_argument(
        '--dry-run', 
        action='store_true',
        help='Show what would be deleted without actually deleting files'
    )
    
    args = parser.parse_args()
    
    # 确认删除操作（除非是dry run）
    if not args.dry_run:
        print("⚠️  WARNING: This will permanently delete negative frame image files!")
        print(f"   Target directory: {args.root_dir}")
        response = input("\nAre you sure you want to continue? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("❌ Operation cancelled")
            return
        print()
    
    remove_negative_frames(args.root_dir, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
