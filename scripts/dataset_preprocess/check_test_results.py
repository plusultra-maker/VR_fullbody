#!/usr/bin/env python3
"""
快速检查测试结果中的bbox有效性
"""
import pickle
import sys
import numpy as np

def check_bbox_validity(pkl_path):
    """检查PKL文件中bbox的有效性"""
    print(f"\n{'='*80}")
    print(f"检查文件: {pkl_path}")
    print(f"{'='*80}")
    
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print(f"❌ 文件不存在: {pkl_path}")
        return False
    
    data_list = data.get('data_list', [])
    total = len(data_list)
    
    if total == 0:
        print("❌ 数据列表为空！")
        return False
    
    print(f"总样本数: {total}")
    
    # 统计bbox有效性
    valid_count = 0
    fallback_count = 0
    scores = []
    
    for item in data_list:
        bbox_raw = item.get('bbox_3rd_raw', [0, 0, 1280, 720, 0])
        score = bbox_raw[4] if len(bbox_raw) > 4 else 0
        
        if score > 0:
            valid_count += 1
            scores.append(score)
        else:
            fallback_count += 1
    
    print(f"\n检测统计:")
    print(f"  ✅ 有效检测: {valid_count} ({valid_count/total*100:.1f}%)")
    print(f"  ❌ Fallback: {fallback_count} ({fallback_count/total*100:.1f}%)")
    
    if scores:
        scores = np.array(scores)
        print(f"\n检测置信度:")
        print(f"  平均值: {scores.mean():.3f}")
        print(f"  中位数: {np.median(scores):.3f}")
        print(f"  最小值: {scores.min():.3f}")
        print(f"  最大值: {scores.max():.3f}")
    
    # 显示前5个样本的详细信息
    print(f"\n前5个样本:")
    for i, item in enumerate(data_list[:5]):
        bbox_raw = item.get('bbox_3rd_raw', [0, 0, 1280, 720, 0])
        score = bbox_raw[4] if len(bbox_raw) > 4 else 0
        img_path = item.get('3rd_img_path', 'unknown')
        print(f"  [{i}] {img_path}")
        print(f"      bbox: [{bbox_raw[0]:.1f}, {bbox_raw[1]:.1f}, {bbox_raw[2]:.1f}, {bbox_raw[3]:.1f}]")
        print(f"      score: {score:.3f} {'✅' if score > 0 else '❌ FALLBACK'}")
    
    # 判断测试是否成功
    success = valid_count > total * 0.8  # 至少80%有效
    
    if success:
        print(f"\n{'='*80}")
        print(f"✅ 测试通过！bbox检测有效率: {valid_count/total*100:.1f}%")
        print(f"{'='*80}")
    else:
        print(f"\n{'='*80}")
        print(f"❌ 测试失败！有效检测率过低: {valid_count/total*100:.1f}%")
        print(f"{'='*80}")
    
    return success

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python check_test_results.py <pkl_path> [pkl_path2 ...]")
        sys.exit(1)
    
    all_success = True
    for pkl_path in sys.argv[1:]:
        success = check_bbox_validity(pkl_path)
        all_success = all_success and success
    
    if all_success:
        print(f"\n🎉 所有测试文件都通过检查！")
        sys.exit(0)
    else:
        print(f"\n⚠️  部分测试文件未通过检查")
        sys.exit(1)
