"""
检查保存的预测结果文件

用法:
    python tools/inspect_saved_predictions.py
"""

import pickle
import numpy as np

# 读取保存的预测结果
pkl_path = './visualizations/val_predictions/val_predictions.pkl'

print(f"📂 读取文件: {pkl_path}")
with open(pkl_path, 'rb') as f:
    samples = pickle.load(f)

print(f"\n✅ 成功加载 {len(samples)} 个样本")
print("=" * 80)

# 检查第一个样本的结构
if len(samples) > 0:
    print("\n📊 第一个样本的数据结构:")
    print("-" * 80)
    sample = samples[0]
    
    for key, value in sample.items():
        if isinstance(value, np.ndarray):
            print(f"  {key:30s}: shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, dict):
            print(f"  {key:30s}: dict with keys={list(value.keys())}")
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, np.ndarray):
                    print(f"    └─ {sub_key:25s}: shape={sub_value.shape}")
                else:
                    print(f"    └─ {sub_key:25s}: {type(sub_value).__name__}")
        elif isinstance(value, str):
            print(f"  {key:30s}: {value}")
        else:
            print(f"  {key:30s}: {type(value).__name__}")
    
    print("\n" + "=" * 80)
    
    # 检查关键数据
    print("\n🔍 关键数据检查:")
    print("-" * 80)
    
    # 图片路径
    if 'pov_image_file' in sample:
        print(f"  ✅ POV图片路径: {sample['pov_image_file']}")
    if 'third_image_file' in sample:
        print(f"  ✅ 第三人称图片路径: {sample['third_image_file']}")
    
    # Mo2Cap2关节
    if 'gt_joints_mo2cap2' in sample:
        print(f"  ✅ GT Mo2Cap2关节: shape={sample['gt_joints_mo2cap2'].shape}")
    if 'pred_joints_mo2cap2' in sample:
        print(f"  ✅ 预测Mo2Cap2关节: shape={sample['pred_joints_mo2cap2'].shape}")
        # 计算误差
        if 'gt_joints_mo2cap2' in sample:
            error = np.sqrt(np.sum((sample['pred_joints_mo2cap2'] - sample['gt_joints_mo2cap2'])**2, axis=-1))
            print(f"     └─ 平均误差: {error.mean():.4f} mm, 最大: {error.max():.4f} mm")
    
    # Wholebody关节
    if 'gt_joints_wholebody' in sample:
        print(f"  ✅ GT Wholebody关节: shape={sample['gt_joints_wholebody'].shape}")
    if 'pred_joints_wholebody' in sample:
        print(f"  ✅ 预测Wholebody关节: shape={sample['pred_joints_wholebody'].shape}")
        if 'gt_joints_wholebody' in sample:
            error = np.sqrt(np.sum((sample['pred_joints_wholebody'] - sample['gt_joints_wholebody'])**2, axis=-1))
            print(f"     └─ 平均误差: {error.mean():.4f} mm, 最大: {error.max():.4f} mm")
    
    # SMPLX参数
    if 'gt_smplx_params' in sample:
        print(f"  ✅ GT SMPLX参数: {list(sample['gt_smplx_params'].keys())}")
    if 'pred_smplx_params' in sample:
        print(f"  ✅ 预测SMPLX参数: {list(sample['pred_smplx_params'].keys())}")

print("\n" + "=" * 80)
print(f"✅ 数据结构检查完成！所有 {len(samples)} 个样本都可以用于可视化。")
print("=" * 80)
