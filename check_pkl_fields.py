#!/usr/bin/env python3
"""检查生成的PKL文件，验证所有新增字段"""

import pickle
import numpy as np

pkl_path = "datasets/bedlam_test_equidistant_hand_bbox.pkl"

print(f"Loading PKL: {pkl_path}")
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

print(f"\n{'='*80}")
print(f"PKL文件结构检查")
print(f"{'='*80}")

# 顶层键
print(f"\n[顶层键]")
for key in data.keys():
    if key == 'data_list':
        print(f"  {key}: list with {len(data[key])} items")
    else:
        print(f"  {key}: {type(data[key])}")

# 检查第一个样本
sample = data['data_list'][0]

print(f"\n{'='*80}")
print(f"样本数据项字段检查（Sample 0）")
print(f"{'='*80}")

# 列出所有字段
print(f"\n[所有字段列表] (共{len(sample)}个)")
for i, key in enumerate(sorted(sample.keys()), 1):
    value = sample[key]
    if isinstance(value, np.ndarray):
        print(f"  {i:2d}. {key:40s} -> ndarray {value.shape}, dtype={value.dtype}")
    elif isinstance(value, dict):
        print(f"  {i:2d}. {key:40s} -> dict with keys: {list(value.keys())}")
    elif isinstance(value, (list, tuple)):
        print(f"  {i:2d}. {key:40s} -> {type(value).__name__} len={len(value)}")
    else:
        print(f"  {i:2d}. {key:40s} -> {type(value).__name__}: {value}")

# 重点检查新增字段
print(f"\n{'='*80}")
print(f"新增字段详细检查")
print(f"{'='*80}")

# 1. Gender
print(f"\n[1] Gender字段")
print(f"  value: {sample.get('gender', 'N/A')}")
print(f"  type: {type(sample.get('gender', 'N/A'))}")

# 2. BBox归一化 (3rd view)
print(f"\n[2] 3rd View BBox归一化")
bbox_3rd_norm = sample.get('bbox_3rd_norm')
if bbox_3rd_norm:
    print(f"  Human BBox (归一化):")
    for k, v in bbox_3rd_norm.items():
        print(f"    {k}: {v:.6f}")
    # 验证范围
    valid = all(0 <= v <= 1 for v in bbox_3rd_norm.values())
    print(f"  ✅ 所有值在[0,1]范围内" if valid else "  ❌ 有值超出[0,1]范围")
else:
    print(f"  ❌ 未找到bbox_3rd_norm字段")

left_hand_3rd_norm = sample.get('left_hand_bbox_3rd_norm')
if left_hand_3rd_norm:
    print(f"  Left Hand BBox (归一化):")
    for k, v in left_hand_3rd_norm.items():
        print(f"    {k}: {v:.6f}")
    valid = all(0 <= v <= 1 for v in left_hand_3rd_norm.values())
    print(f"  ✅ 所有值在[0,1]范围内" if valid else "  ❌ 有值超出[0,1]范围")
else:
    print(f"  ❌ 未找到left_hand_bbox_3rd_norm字段")

right_hand_3rd_norm = sample.get('right_hand_bbox_3rd_norm')
if right_hand_3rd_norm:
    print(f"  Right Hand BBox (归一化):")
    for k, v in right_hand_3rd_norm.items():
        print(f"    {k}: {v:.6f}")
    valid = all(0 <= v <= 1 for v in right_hand_3rd_norm.values())
    print(f"  ✅ 所有值在[0,1]范围内" if valid else "  ❌ 有值超出[0,1]范围")
else:
    print(f"  ❌ 未找到right_hand_bbox_3rd_norm字段")

# 3. Equidistant Hand BBox
print(f"\n[3] Equidistant Hand BBox (球面坐标)")
left_equid = sample.get('bbox_ego_left_hand_equid')
if left_equid:
    print(f"  Left Hand (Equidistant):")
    for k, v in left_equid.items():
        if isinstance(v, (int, float)):
            print(f"    {k}: {v:.6f}")
        elif isinstance(v, np.ndarray):
            print(f"    {k}: {v}")
        else:
            print(f"    {k}: {v}")
else:
    print(f"  ❌ 未找到bbox_ego_left_hand_equid字段")

right_equid = sample.get('bbox_ego_right_hand_equid')
if right_equid:
    print(f"  Right Hand (Equidistant):")
    for k, v in right_equid.items():
        if isinstance(v, (int, float)):
            print(f"    {k}: {v:.6f}")
        elif isinstance(v, np.ndarray):
            print(f"    {k}: {v}")
        else:
            print(f"    {k}: {v}")
else:
    print(f"  ❌ 未找到bbox_ego_right_hand_equid字段")

# 4. Visibility
print(f"\n[4] Visibility字段")
print(f"  left_hand_visibility_3rd: {sample.get('left_hand_visibility_3rd', 'N/A')}")
print(f"  right_hand_visibility_3rd: {sample.get('right_hand_visibility_3rd', 'N/A')}")
print(f"  left_hand_visibility_ego: {sample.get('left_hand_visibility_ego', 'N/A')}")
print(f"  right_hand_visibility_ego: {sample.get('right_hand_visibility_ego', 'N/A')}")

# 5. Ego Camera Pose
print(f"\n[5] Ego Camera Pose")
ego_cam_pose = sample.get('ego_camera_pose')
if ego_cam_pose:
    print(f"  Keys: {list(ego_cam_pose.keys())}")
    for k, v in ego_cam_pose.items():
        if isinstance(v, np.ndarray):
            print(f"    {k}: {v} (shape={v.shape})")
        else:
            print(f"    {k}: {v}")
else:
    print(f"  ❌ 未找到ego_camera_pose字段")

# 统计所有样本
print(f"\n{'='*80}")
print(f"全部样本统计")
print(f"{'='*80}")

genders = [s.get('gender', 'unknown') for s in data['data_list']]
print(f"\nGender分布:")
from collections import Counter
gender_counts = Counter(genders)
for g, c in gender_counts.items():
    print(f"  {g}: {c} ({c/len(genders)*100:.1f}%)")

# 检查归一化bbox范围
print(f"\n3rd View BBox归一化范围检查:")
all_valid = True
for i, s in enumerate(data['data_list']):
    bbox_norm = s.get('bbox_3rd_norm')
    if bbox_norm:
        if not all(0 <= v <= 1 for v in bbox_norm.values()):
            print(f"  ❌ Sample {i}: 有值超出[0,1]范围")
            all_valid = False
if all_valid:
    print(f"  ✅ 所有样本的bbox归一化值都在[0,1]范围内")

# Equidistant bbox有效性统计
print(f"\nEquidistant Hand BBox有效性:")
left_valid = sum(1 for s in data['data_list'] if s.get('bbox_ego_left_hand_equid', {}).get('valid', False))
right_valid = sum(1 for s in data['data_list'] if s.get('bbox_ego_right_hand_equid', {}).get('valid', False))
print(f"  Left hand valid: {left_valid}/{len(data['data_list'])} ({left_valid/len(data['data_list'])*100:.1f}%)")
print(f"  Right hand valid: {right_valid}/{len(data['data_list'])} ({right_valid/len(data['data_list'])*100:.1f}%)")

# Visibility统计
print(f"\nVisibility统计:")
vis_3rd_left = [s.get('left_hand_visibility_3rd', 0) for s in data['data_list']]
vis_3rd_right = [s.get('right_hand_visibility_3rd', 0) for s in data['data_list']]
vis_ego_left = [s.get('left_hand_visibility_ego', 0) for s in data['data_list']]
vis_ego_right = [s.get('right_hand_visibility_ego', 0) for s in data['data_list']]

print(f"  3rd view:")
print(f"    Left:  mean={np.mean(vis_3rd_left):.3f}, min={np.min(vis_3rd_left):.3f}, max={np.max(vis_3rd_left):.3f}")
print(f"    Right: mean={np.mean(vis_3rd_right):.3f}, min={np.min(vis_3rd_right):.3f}, max={np.max(vis_3rd_right):.3f}")
print(f"  Ego view:")
print(f"    Left:  mean={np.mean(vis_ego_left):.3f}, min={np.min(vis_ego_left):.3f}, max={np.max(vis_ego_left):.3f}")
print(f"    Right: mean={np.mean(vis_ego_right):.3f}, min={np.min(vis_ego_right):.3f}, max={np.max(vis_ego_right):.3f}")

print(f"\n{'='*80}")
print(f"✅ PKL检查完成")
print(f"{'='*80}")
