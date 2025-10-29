#!/usr/bin/env python3
"""
分析bbox预处理的checkpoint，查看失败案例的详细信息
"""

import pickle
import sys

def analyze_checkpoint(checkpoint_path):
    """分析checkpoint中的数据"""
    print(f"分析checkpoint: {checkpoint_path}")
    print("=" * 60)
    
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    
    data_list = checkpoint['data_list']
    last_idx = checkpoint['last_idx']
    
    print(f"已处理数据: {len(data_list)} 条")
    print(f"最后处理索引: {last_idx}")
    
    # 统计成功和失败
    success_count = 0
    fail_count = 0
    fail_cases = []
    
    for idx, item in enumerate(data_list):
        if item.get('bbox_3rd_raw') is not None:
            success_count += 1
        else:
            fail_count += 1
            fail_cases.append({
                'idx': idx,
                'pov_img': item['pov_img_path'],
                '3rd_img': item['3rd_img_path'],
                'bbox_3rd': item.get('bbox_3rd'),
                'bbox_3rd_raw': item.get('bbox_3rd_raw')
            })
    
    print(f"\n统计:")
    print(f"  成功: {success_count} ({success_count/len(data_list)*100:.1f}%)")
    print(f"  失败: {fail_count} ({fail_count/len(data_list)*100:.1f}%)")
    
    if fail_count > 0:
        print(f"\n失败案例 (共{fail_count}个):")
        print("-" * 60)
        
        # 显示前10个失败案例
        for i, case in enumerate(fail_cases[:10]):
            print(f"\n[{i+1}] 索引: {case['idx']}")
            print(f"    3rd图像: {case['3rd_img']}")
            print(f"    bbox_3rd: {case['bbox_3rd']}")
            print(f"    bbox_3rd_raw: {case['bbox_3rd_raw']}")
        
        if fail_count > 10:
            print(f"\n... 还有 {fail_count - 10} 个失败案例")
    
    return {
        'total': len(data_list),
        'success': success_count,
        'fail': fail_count,
        'fail_cases': fail_cases
    }


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python analyze_bbox_checkpoint.py <checkpoint.pkl>")
        print("\n示例:")
        print("  python analyze_bbox_checkpoint.py data/bedlam_dual/annotations/checkpoints/train_with_bbox_checkpoint.pkl")
        sys.exit(1)
    
    checkpoint_path = sys.argv[1]
    result = analyze_checkpoint(checkpoint_path)
    
    # 可以进一步分析失败案例
    if result['fail'] > 0:
        print(f"\n建议:")
        print(f"  1. 检查失败图像是否存在: ls -lh data/bedlam_dual/images_3rd/<失败的图像文件>")
        print(f"  2. 可视化失败案例，看是否检测器真的无法检测到人")
        print(f"  3. 考虑降低conf_thr阈值（当前默认0.5）")
