#!/usr/bin/env python3
"""
验证更新后的PKL文件格式
"""

import pickle
import sys
import numpy as np

def verify_pkl(pkl_path):
    print(f"\n{'='*80}")
    print(f"📂 验证PKL文件: {pkl_path}")
    print(f"{'='*80}")
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"\n✅ 总样本数: {len(data_list)}")
    
    if len(data_list) == 0:
        print("❌ 数据列表为空！")
        return
    
    # 检查第一个样本
    sample = data_list[0]
    print(f"\n📊 样本键值: {list(sample.keys())}")
    
    # 检查关节数据
    print(f"\n🔍 关节数据检查:")
    
    if 'mo2cap2_local_joints' in sample:
        mo2cap2 = sample['mo2cap2_local_joints']
        print(f"   ✅ mo2cap2_local_joints: {mo2cap2.shape} (期望: (15, 3))")
        print(f"      范围: [{mo2cap2.min():.3f}, {mo2cap2.max():.3f}]")
    
    if 'smplx_body_joints' in sample:
        body = sample['smplx_body_joints']
        print(f"   ✅ smplx_body_joints: {body.shape} (期望: (25, 3))")
        print(f"      范围: [{body.min():.3f}, {body.max():.3f}]")
        print(f"      以pelvis为原点")
    else:
        print(f"   ❌ 缺少 smplx_body_joints")
    
    if 'left_hand_local_joints' in sample:
        left_hand = sample['left_hand_local_joints']
        print(f"   ✅ left_hand_local_joints: {left_hand.shape} (期望: (15, 3))")
        print(f"      范围: [{left_hand.min():.3f}, {left_hand.max():.3f}]")
        print(f"      以left_wrist为原点 ⭐")
    else:
        print(f"   ❌ 缺少 left_hand_local_joints")
    
    if 'right_hand_local_joints' in sample:
        right_hand = sample['right_hand_local_joints']
        print(f"   ✅ right_hand_local_joints: {right_hand.shape} (期望: (15, 3))")
        print(f"      范围: [{right_hand.min():.3f}, {right_hand.max():.3f}]")
        print(f"      以right_wrist为原点 ⭐")
    else:
        print(f"   ❌ 缺少 right_hand_local_joints")
    
    if 'wholebody_local_joints' in sample:
        wholebody = sample['wholebody_local_joints']
        print(f"   ✅ wholebody_local_joints: {wholebody.shape} (期望: (55, 3))")
        print(f"      范围: [{wholebody.min():.3f}, {wholebody.max():.3f}]")
        print(f"      以pelvis为原点 (已弃用)")
    
    # 检查bbox数据
    print(f"\n🔍 Bbox数据检查:")
    if 'bbox_3rd' in sample:
        bbox = sample['bbox_3rd']
        print(f"   ✅ bbox_3rd: {bbox.shape} (XYWH格式)")
        print(f"      值: {bbox}")
    
    if 'bbox_3rd_raw' in sample:
        bbox_raw = sample['bbox_3rd_raw']
        print(f"   ✅ bbox_3rd_raw: {bbox_raw.shape} (XYXY + score)")
        print(f"      值: {bbox_raw}")
    
    # 检查SMPLX参数
    print(f"\n🔍 SMPLX参数检查:")
    if 'smplx_params' in sample:
        params = sample['smplx_params']
        print(f"   ✅ smplx_params 键值: {list(params.keys())}")
        if 'body_pose' in params:
            print(f"      body_pose shape: {params['body_pose'].shape}")
        if 'betas' in params:
            print(f"      betas shape: {params['betas'].shape}")
    
    # 统计检查
    print(f"\n📈 批量检查（前100个样本）:")
    check_samples = min(100, len(data_list))
    
    has_body = sum(1 for s in data_list[:check_samples] if 'smplx_body_joints' in s)
    has_left_hand = sum(1 for s in data_list[:check_samples] if 'left_hand_local_joints' in s)
    has_right_hand = sum(1 for s in data_list[:check_samples] if 'right_hand_local_joints' in s)
    
    print(f"   smplx_body_joints: {has_body}/{check_samples} ({has_body/check_samples*100:.1f}%)")
    print(f"   left_hand_local_joints: {has_left_hand}/{check_samples} ({has_left_hand/check_samples*100:.1f}%)")
    print(f"   right_hand_local_joints: {has_right_hand}/{check_samples} ({has_right_hand/check_samples*100:.1f}%)")
    
    if has_body == check_samples and has_left_hand == check_samples and has_right_hand == check_samples:
        print(f"\n✅ 所有关键字段完整！")
    else:
        print(f"\n⚠️  部分样本缺少关键字段")
    
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python verify_updated_pkl.py <pkl_path>")
        sys.exit(1)
    
    pkl_path = sys.argv[1]
    verify_pkl(pkl_path)
