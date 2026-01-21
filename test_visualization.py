#!/usr/bin/env python3
"""
测试可视化脚本能否正确处理新模型的预测结果
"""
import pickle
import numpy as np
import sys

def test_pkl_structure(pkl_path):
    """测试PKL文件结构"""
    print("="*80)
    print("Testing PKL Structure for Visualization")
    print("="*80)
    
    # 加载数据
    print(f"\n📂 Loading: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        samples = pickle.load(f)
    
    print(f"   ✅ Loaded {len(samples)} samples")
    
    if len(samples) == 0:
        print("   ❌ No samples found!")
        return False
    
    # 检查第一个样本
    sample = samples[0]
    print(f"\n📊 First sample keys: {list(sample.keys())}")
    
    # 检查各个部分的joints
    checks = {
        'pov_image_file': ('str', None),
        'third_image_file': ('str', None),
        'gt_joints_body': ('array', (25, 3)),
        'pred_joints_body': ('array', (25, 3)),
        'gt_joints_left_hand': ('array', (15, 3)),
        'pred_joints_left_hand': ('array', (15, 3)),
        'gt_joints_right_hand': ('array', (15, 3)),
        'pred_joints_right_hand': ('array', (15, 3)),
        'gt_joints_wholebody': ('array', (55, 3)),
        'pred_joints_wholebody': ('array', (55, 3)),
    }
    
    print("\n" + "-"*80)
    print("Checking Required Fields:")
    print("-"*80)
    
    all_passed = True
    for key, (expected_type, expected_shape) in checks.items():
        if key in sample:
            value = sample[key]
            if expected_type == 'str':
                if isinstance(value, str):
                    print(f"✅ {key}: {value}")
                else:
                    print(f"❌ {key}: Expected str, got {type(value)}")
                    all_passed = False
            elif expected_type == 'array':
                if isinstance(value, np.ndarray):
                    if value.shape == expected_shape:
                        print(f"✅ {key}: shape {value.shape}")
                    else:
                        print(f"⚠️  {key}: Expected shape {expected_shape}, got {value.shape}")
                        all_passed = False
                else:
                    print(f"❌ {key}: Expected numpy array, got {type(value)}")
                    all_passed = False
        else:
            print(f"⚠️  {key}: Missing (optional)")
    
    # 检查SMPLX参数
    print("\n" + "-"*80)
    print("Checking SMPLX Parameters:")
    print("-"*80)
    
    for prefix in ['gt', 'pred']:
        key = f'{prefix}_smplx_params'
        if key in sample:
            params = sample[key]
            print(f"✅ {key}:")
            for param_name in ['global_orient', 'body_pose', 'left_hand_pose', 
                             'right_hand_pose', 'betas', 'transl']:
                if param_name in params:
                    val = params[param_name]
                    if isinstance(val, np.ndarray):
                        print(f"   - {param_name}: shape {val.shape}")
                    else:
                        print(f"   - {param_name}: {type(val)}")
                else:
                    print(f"   ⚠️ {param_name}: missing")
        else:
            print(f"⚠️  {key}: Missing")
    
    # 随机检查几个样本
    if len(samples) > 5:
        print("\n" + "-"*80)
        print("Random Check (samples 1, 10, 50, 100, -1):")
        print("-"*80)
        for idx in [1, 10, 50, 100, len(samples)-1]:
            if idx < len(samples):
                s = samples[idx]
                body_ok = 'pred_joints_body' in s and s['pred_joints_body'].shape == (25, 3)
                hand_ok = ('pred_joints_left_hand' in s and s['pred_joints_left_hand'].shape == (15, 3) and
                          'pred_joints_right_hand' in s and s['pred_joints_right_hand'].shape == (15, 3))
                status = "✅" if (body_ok and hand_ok) else "❌"
                print(f"{status} Sample {idx}: body={body_ok}, hands={hand_ok}")
    
    print("\n" + "="*80)
    if all_passed:
        print("✅ PKL structure is compatible with visualization script!")
    else:
        print("⚠️  Some fields have unexpected format")
    print("="*80)
    
    return all_passed


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python test_visualization.py <pkl_path>")
        print("Example: python test_visualization.py ./visualizations/rp_fullseq_predictions/val_predictions.pkl")
        sys.exit(1)
    
    pkl_path = sys.argv[1]
    test_pkl_structure(pkl_path)
