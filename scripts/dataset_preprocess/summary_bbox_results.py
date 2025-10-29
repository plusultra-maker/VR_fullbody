#!/usr/bin/env python3
"""
生成bbox预处理的摘要报告
"""

import pickle
import sys
import os

def generate_summary_report(pkl_path, failed_cases_path=None):
    """生成摘要报告"""
    print("=" * 80)
    print(f"Bbox预处理摘要报告")
    print("=" * 80)
    print(f"PKL文件: {pkl_path}")
    print()
    
    if not os.path.exists(pkl_path):
        print(f"❌ 文件不存在: {pkl_path}")
        return
    
    # 读取PKL
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    total = len(data_list)
    
    # 统计
    success = 0
    failed = 0
    reasons = {
        'no_detection': 0,
        'low_confidence': 0,
        'img_read_error': 0,
        'inference_error': 0
    }
    
    has_bbox_field = 0
    no_bbox_field = 0
    
    for item in data_list:
        # 检查是否有bbox_detection_failed字段
        if 'bbox_detection_failed' in item:
            has_bbox_field += 1
            if item['bbox_detection_failed']:
                failed += 1
                reason = item.get('bbox_failure_reason', 'unknown')
                if reason in reasons:
                    reasons[reason] += 1
            else:
                success += 1
        else:
            no_bbox_field += 1
    
    # 打印统计
    print(f"📊 总体统计")
    print("-" * 80)
    print(f"  总样本数: {total}")
    print(f"  已处理样本: {has_bbox_field} ({has_bbox_field/total*100:.1f}%)")
    print(f"  未处理样本: {no_bbox_field} ({no_bbox_field/total*100:.1f}%)")
    print()
    
    if has_bbox_field > 0:
        print(f"✅ 检测成功: {success} ({success/has_bbox_field*100:.2f}%)")
        print(f"❌ 检测失败: {failed} ({failed/has_bbox_field*100:.2f}%)")
        print()
        
        if failed > 0:
            print(f"📋 失败原因分布")
            print("-" * 80)
            for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
                if count > 0:
                    print(f"  {reason:20s}: {count:4d} ({count/failed*100:5.1f}%)")
            print()
    
    # 检查是否有失败案例文件
    if failed_cases_path and os.path.exists(failed_cases_path):
        print(f"📄 失败案例列表: {failed_cases_path}")
        with open(failed_cases_path, 'r') as f:
            lines = f.readlines()
            print(f"   共 {len([l for l in lines if l.strip() and not l.startswith('#')])} 行")
    elif failed > 0:
        potential_path = pkl_path.replace('.pkl', '_failed_cases.txt')
        if os.path.exists(potential_path):
            print(f"📄 失败案例列表: {potential_path}")
        else:
            print(f"⚠️  失败案例列表未找到")
    
    print()
    print("=" * 80)
    
    # 返回统计数据
    return {
        'total': total,
        'processed': has_bbox_field,
        'success': success,
        'failed': failed,
        'reasons': reasons
    }


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python summary_bbox_results.py <pkl_path>")
        print("\n示例:")
        print("  python summary_bbox_results.py data/bedlam_dual/annotations/train_with_bbox.pkl")
        sys.exit(1)
    
    pkl_path = sys.argv[1]
    generate_summary_report(pkl_path)
