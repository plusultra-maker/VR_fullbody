#!/usr/bin/env python3
"""
验证BEDLAM数据集的visibility逻辑是否正确

检查项：
1. 预处理PKL中的visibility值范围和分布
2. Split后的train.pkl中所有样本的hand joints是否都在投影范围内
3. 统计occlusion情况（visibility < 0.25的比例）
"""

import pickle
import numpy as np
import argparse
from pathlib import Path


def check_pkl_visibility(pkl_path, is_split=False):
    """
    检查PKL文件中的visibility数据
    
    Args:
        pkl_path: PKL文件路径
        is_split: 是否是split后的文件（train.pkl/val.pkl）
    """
    print(f"\n{'='*80}")
    print(f"检查文件: {pkl_path}")
    print(f"{'='*80}")
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    else:
        data_list = data
    
    print(f"✅ 样本总数: {len(data_list)}")
    
    # Hand joint indices
    left_hand_indices = [20] + list(range(25, 40))   # 16 joints
    right_hand_indices = [21] + list(range(40, 55))  # 16 joints
    all_hand_indices = left_hand_indices + right_hand_indices
    
    # Statistics
    stats = {
        'visibility_3rd_left': [],
        'visibility_3rd_right': [],
        'visibility_ego_left': [],
        'visibility_ego_right': [],
        'invalid_joints_3rd': 0,
        'invalid_joints_ego': 0,
        'low_vis_3rd_left': 0,
        'low_vis_3rd_right': 0,
        'low_vis_ego_left': 0,
        'low_vis_ego_right': 0,
    }
    
    threshold = 0.25
    
    for item in data_list:
        # Visibility values
        lh_vis_3rd = item.get('left_hand_visibility_3rd', None)
        rh_vis_3rd = item.get('right_hand_visibility_3rd', None)
        lh_vis_ego = item.get('left_hand_visibility_ego', None)
        rh_vis_ego = item.get('right_hand_visibility_ego', None)
        
        if lh_vis_3rd is not None:
            stats['visibility_3rd_left'].append(lh_vis_3rd)
            if lh_vis_3rd < threshold:
                stats['low_vis_3rd_left'] += 1
        
        if rh_vis_3rd is not None:
            stats['visibility_3rd_right'].append(rh_vis_3rd)
            if rh_vis_3rd < threshold:
                stats['low_vis_3rd_right'] += 1
        
        if lh_vis_ego is not None:
            stats['visibility_ego_left'].append(lh_vis_ego)
            if lh_vis_ego < threshold:
                stats['low_vis_ego_left'] += 1
        
        if rh_vis_ego is not None:
            stats['visibility_ego_right'].append(rh_vis_ego)
            if rh_vis_ego < threshold:
                stats['low_vis_ego_right'] += 1
        
        # Check 2D joints (if available)
        j2d_3rd = item.get('joints_2d_3rd')
        j2d_ego = item.get('joints_2d_ego')
        
        if j2d_3rd is not None:
            j2d_3rd = np.array(j2d_3rd)
            # Check if any hand joint is invalid
            has_invalid = np.any(j2d_3rd[all_hand_indices, 0] < 0) or \
                         np.any(j2d_3rd[all_hand_indices, 1] < 0)
            if has_invalid:
                stats['invalid_joints_3rd'] += 1
        
        if j2d_ego is not None:
            j2d_ego = np.array(j2d_ego)
            has_invalid = np.any(j2d_ego[all_hand_indices, 0] < 0) or \
                         np.any(j2d_ego[all_hand_indices, 1] < 0)
            if has_invalid:
                stats['invalid_joints_ego'] += 1
    
    # Print statistics
    print(f"\n📊 Visibility Statistics:")
    print(f"   Threshold for low visibility: {threshold}")
    
    total = len(data_list)
    
    if stats['visibility_3rd_left']:
        vis = np.array(stats['visibility_3rd_left'])
        print(f"\n   3rd View - Left Hand:")
        print(f"     Mean visibility: {vis.mean():.3f}")
        print(f"     Median:          {np.median(vis):.3f}")
        print(f"     Min/Max:         {vis.min():.3f} / {vis.max():.3f}")
        print(f"     Low vis (< {threshold}): {stats['low_vis_3rd_left']}/{total} ({stats['low_vis_3rd_left']/total*100:.1f}%)")
    
    if stats['visibility_3rd_right']:
        vis = np.array(stats['visibility_3rd_right'])
        print(f"\n   3rd View - Right Hand:")
        print(f"     Mean visibility: {vis.mean():.3f}")
        print(f"     Median:          {np.median(vis):.3f}")
        print(f"     Min/Max:         {vis.min():.3f} / {vis.max():.3f}")
        print(f"     Low vis (< {threshold}): {stats['low_vis_3rd_right']}/{total} ({stats['low_vis_3rd_right']/total*100:.1f}%)")
    
    if stats['visibility_ego_left']:
        vis = np.array(stats['visibility_ego_left'])
        print(f"\n   Ego View - Left Hand:")
        print(f"     Mean visibility: {vis.mean():.3f}")
        print(f"     Median:          {np.median(vis):.3f}")
        print(f"     Min/Max:         {vis.min():.3f} / {vis.max():.3f}")
        print(f"     Low vis (< {threshold}): {stats['low_vis_ego_left']}/{total} ({stats['low_vis_ego_left']/total*100:.1f}%)")
    
    if stats['visibility_ego_right']:
        vis = np.array(stats['visibility_ego_right'])
        print(f"\n   Ego View - Right Hand:")
        print(f"     Mean visibility: {vis.mean():.3f}")
        print(f"     Median:          {np.median(vis):.3f}")
        print(f"     Min/Max:         {vis.min():.3f} / {vis.max():.3f}")
        print(f"     Low vis (< {threshold}): {stats['low_vis_ego_right']}/{total} ({stats['low_vis_ego_right']/total*100:.1f}%)")
    
    print(f"\n🔍 Joint Projection Range Check:")
    print(f"   3rd view samples with invalid joints: {stats['invalid_joints_3rd']}/{total} ({stats['invalid_joints_3rd']/total*100:.1f}%)")
    print(f"   Ego view samples with invalid joints: {stats['invalid_joints_ego']}/{total} ({stats['invalid_joints_ego']/total*100:.1f}%)")
    
    if is_split:
        print(f"\n{'='*80}")
        if stats['invalid_joints_3rd'] > 0 or stats['invalid_joints_ego'] > 0:
            print(f"❌ WARNING: Split file contains samples with invalid joints!")
            print(f"   This should NOT happen if --filter_clean was used correctly.")
        else:
            print(f"✅ PASS: All samples have valid hand joints in both views")
        print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(description='Validate BEDLAM visibility data')
    parser.add_argument('--pkl', type=str, required=True, help='PKL file to check')
    parser.add_argument('--is_split', action='store_true', 
                       help='Set if checking split files (train.pkl/val.pkl)')
    
    args = parser.parse_args()
    
    check_pkl_visibility(args.pkl, args.is_split)


if __name__ == '__main__':
    main()
