#!/usr/bin/env python3
"""
Verify that POV and 3rd-person images have 1-to-1 correspondence.
"""

import os
from pathlib import Path
from collections import defaultdict

def verify_correspondence():
    """Check that every POV image has a corresponding 3rd-person image."""
    
    # Define paths
    pov_dir = Path.home() / 'images' / 'gendered_0_499' / 'image_part1_0_499_pov'
    third_dir = Path.home() / 'images' / 'gendered_0_499' / 'image_part1_0_499_3rd_flat'
    
    print("=" * 80)
    print("BEDLAM POV & 3rd-Person Image Correspondence Verification")
    print("=" * 80)
    
    # Get all POV images
    pov_images = sorted(pov_dir.glob('*.png'))
    print(f"\n📊 POV images: {len(pov_images)}")
    
    # Get all 3rd images
    third_images = sorted(third_dir.glob('*.png'))
    print(f"📊 3rd images: {len(third_images)}")
    
    # Extract sequence and frame info
    def parse_filename(filename, view_type):
        """
        Parse filename to extract seq and frame numbers.
        POV format: seq_XXXXXX_frame_YYYY_ego.png
        3rd format: seq_XXXXXX_frame_YYYY_3rd.png
        """
        name = filename.stem  # Remove .png
        
        if view_type == 'pov':
            # Remove '_ego' suffix
            name = name.replace('_ego', '')
        elif view_type == '3rd':
            # Remove '_3rd' suffix
            name = name.replace('_3rd', '')
        
        # Now name should be: seq_XXXXXX_frame_YYYY
        parts = name.split('_')
        if len(parts) == 4 and parts[0] == 'seq' and parts[2] == 'frame':
            seq_num = parts[1]
            frame_num = parts[3]
            return (seq_num, frame_num)
        else:
            return None
    
    # Build sets of (seq, frame) tuples
    pov_set = set()
    third_set = set()
    
    print("\n🔍 Parsing filenames...")
    
    for img in pov_images:
        parsed = parse_filename(img, 'pov')
        if parsed:
            pov_set.add(parsed)
        else:
            print(f"   ⚠️  Warning: Could not parse POV filename: {img.name}")
    
    for img in third_images:
        parsed = parse_filename(img, '3rd')
        if parsed:
            third_set.add(parsed)
        else:
            print(f"   ⚠️  Warning: Could not parse 3rd filename: {img.name}")
    
    print(f"✅ Parsed POV images: {len(pov_set)}")
    print(f"✅ Parsed 3rd images: {len(third_set)}")
    
    # Find differences
    print("\n" + "=" * 80)
    print("CORRESPONDENCE ANALYSIS")
    print("=" * 80)
    
    pov_only = pov_set - third_set
    third_only = third_set - pov_set
    common = pov_set & third_set
    
    print(f"\n✅ Images in both POV and 3rd: {len(common)}")
    print(f"⚠️  Images only in POV: {len(pov_only)}")
    print(f"⚠️  Images only in 3rd: {len(third_only)}")
    
    if len(pov_only) > 0:
        print(f"\n📋 Sample POV-only images (first 10):")
        for seq, frame in sorted(pov_only)[:10]:
            print(f"   - seq_{seq}_frame_{frame}")
    
    if len(third_only) > 0:
        print(f"\n📋 Sample 3rd-only images (first 10):")
        for seq, frame in sorted(third_only)[:10]:
            print(f"   - seq_{seq}_frame_{frame}")
    
    # Statistics by sequence
    print("\n" + "=" * 80)
    print("SEQUENCE STATISTICS")
    print("=" * 80)
    
    seq_stats = defaultdict(lambda: {'pov': 0, '3rd': 0, 'both': 0})
    
    for seq, frame in pov_set:
        seq_stats[seq]['pov'] += 1
        if (seq, frame) in third_set:
            seq_stats[seq]['both'] += 1
    
    for seq, frame in third_set:
        seq_stats[seq]['3rd'] += 1
    
    # Find sequences with mismatches
    mismatched_seqs = []
    for seq, stats in seq_stats.items():
        if stats['pov'] != stats['3rd']:
            mismatched_seqs.append((seq, stats))
    
    if len(mismatched_seqs) > 0:
        print(f"\n⚠️  Sequences with mismatched counts: {len(mismatched_seqs)}")
        print(f"\n📋 First 10 mismatched sequences:")
        for seq, stats in sorted(mismatched_seqs)[:10]:
            print(f"   - seq_{seq}: POV={stats['pov']}, 3rd={stats['3rd']}, Both={stats['both']}")
    else:
        print(f"\n✅ All sequences have matching POV and 3rd image counts!")
    
    # Final summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    if len(pov_set) == len(third_set) == len(common):
        print("✅ PERFECT MATCH! All POV images have corresponding 3rd images.")
        print(f"   Total matched pairs: {len(common)}")
    else:
        print("⚠️  MISMATCH DETECTED!")
        print(f"   Matched pairs: {len(common)}")
        print(f"   Missing 3rd images: {len(pov_only)}")
        print(f"   Extra 3rd images: {len(third_only)}")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    verify_correspondence()
