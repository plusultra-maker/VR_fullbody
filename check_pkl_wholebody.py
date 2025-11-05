#!/usr/bin/env python3
"""快速检查PKL文件中是否包含wholebody_local_joints"""

import pickle
import sys

pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_hand_split/val.pkl'

print(f"Checking PKL: {pkl_path}")
print("=" * 80)

try:
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"✅ Loaded {len(data_list)} samples")
    
    if len(data_list) > 0:
        sample = data_list[0]
        print(f"\n📊 First sample keys:")
        for key in sorted(sample.keys()):
            if isinstance(sample[key], (list, tuple)):
                print(f"   {key}: {type(sample[key]).__name__} (len={len(sample[key])})")
            elif hasattr(sample[key], 'shape'):
                print(f"   {key}: {type(sample[key]).__name__} shape={sample[key].shape}")
            else:
                print(f"   {key}: {type(sample[key]).__name__}")
        
        # 特别检查关节字段
        print(f"\n🔍 Joint fields check:")
        joint_fields = [
            'mo2cap2_local_joints',
            'smplx_body_joints',
            'left_hand_local_joints',
            'right_hand_local_joints',
            'wholebody_local_joints'
        ]
        
        for field in joint_fields:
            if field in sample:
                shape = sample[field].shape if hasattr(sample[field], 'shape') else 'N/A'
                print(f"   ✅ {field}: {shape}")
            else:
                print(f"   ❌ {field}: MISSING")
        
        # 检查更多样本
        print(f"\n📊 Checking first 10 samples:")
        for i in range(min(10, len(data_list))):
            sample = data_list[i]
            has_wholebody = 'wholebody_local_joints' in sample
            status = "✅" if has_wholebody else "❌"
            print(f"   Sample {i}: {status} wholebody_local_joints")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("Done!")
