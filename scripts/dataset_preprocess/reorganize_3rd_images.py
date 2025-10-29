#!/usr/bin/env python3
"""
Reorganize BEDLAM 3rd-person view images to match POV structure.

Original structure:
    ~/images/gendered_0_499/image_part1_0_499_3rd/seq_XXXXXX/seq_XXXXXX_YYYY.png

Target structure (same as POV):
    ~/images/gendered_0_499/image_part1_0_499_3rd_flat/seq_XXXXXX_frame_YYYY_3rd.png
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm

def reorganize_3rd_images():
    """Reorganize 3rd-person images from nested folders to flat structure."""
    
    # Define paths
    source_dir = Path.home() / 'images' / 'gendered_0_499' / 'image_part1_0_499_3rd'
    target_dir = Path.home() / 'images' / 'gendered_0_499' / 'image_part1_0_499_3rd_flat'
    
    print(f"📂 Source directory: {source_dir}")
    print(f"📂 Target directory: {target_dir}")
    
    # Create target directory
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ Created target directory: {target_dir}")
    
    # Find all sequence folders
    seq_folders = sorted([d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('seq_')])
    print(f"📊 Found {len(seq_folders)} sequence folders")
    
    # Statistics
    total_images = 0
    processed_images = 0
    
    # Process each sequence folder
    for seq_folder in tqdm(seq_folders, desc="Processing sequences"):
        seq_name = seq_folder.name  # e.g., 'seq_000000'
        
        # Find all images in this sequence
        images = sorted(seq_folder.glob('*.png'))
        total_images += len(images)
        
        for img_path in images:
            # Original name: seq_000000_0002.png
            # Extract frame number (the last part before .png)
            original_name = img_path.name
            parts = original_name.replace('.png', '').split('_')
            
            if len(parts) >= 2:
                frame_num = parts[-1]  # e.g., '0002'
                seq_num = '_'.join(parts[:-1]).replace('seq_', '')  # e.g., '000000'
                
                # New name: seq_000000_frame_0002_3rd.png
                new_name = f"seq_{seq_num}_frame_{frame_num}_3rd.png"
                target_path = target_dir / new_name
                
                # Copy file
                shutil.copy2(img_path, target_path)
                processed_images += 1
            else:
                print(f"⚠️  Warning: Unexpected filename format: {original_name}")
    
    print(f"\n✅ Reorganization complete!")
    print(f"   Total images found: {total_images}")
    print(f"   Images processed: {processed_images}")
    print(f"   Target directory: {target_dir}")
    
    # Verify
    target_images = list(target_dir.glob('*.png'))
    print(f"   Images in target directory: {len(target_images)}")
    
    # Show sample files
    print(f"\n📋 Sample output files:")
    for img in sorted(target_images)[:5]:
        print(f"   - {img.name}")

if __name__ == '__main__':
    reorganize_3rd_images()
