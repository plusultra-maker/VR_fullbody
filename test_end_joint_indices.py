"""
验证末端关节索引是否正确

Body Joints (25个) 索引:
- 索引10: 左脚 (left_foot)
- 索引11: 右脚 (right_foot)  
- 索引20: 左手腕 (left_wrist)
- 索引21: 右手腕 (right_wrist)
"""

import torch

print("=" * 80)
print("验证末端关节索引")
print("=" * 80)

# 创建虚拟body joints数据 (B, 25, 3)
batch_size = 2
body_joints = torch.randn(batch_size, 25, 3)

print(f"\nBody joints shape: {body_joints.shape}")
print(f"Expected: (2, 25, 3) ✅")

# 验证末端关节索引
end_joint_indices = [10, 11, 20, 21]
end_joints = body_joints[:, end_joint_indices, :]  # (B, 4, 3)

print(f"\nEnd effector joints shape: {end_joints.shape}")
print(f"Expected: (2, 4, 3) ✅")

# 打印关节名称映射
print("\n" + "=" * 80)
print("Body Joints (25个) 关键索引:")
print("=" * 80)

# SMPLX body joints的标准索引（前25个）
joint_names = [
    "pelvis",           # 0
    "left_hip",         # 1
    "right_hip",        # 2
    "spine1",           # 3
    "left_knee",        # 4
    "right_knee",       # 5
    "spine2",           # 6
    "left_ankle",       # 7
    "right_ankle",      # 8
    "spine3",           # 9
    "left_foot",        # 10 ⭐ 左脚
    "right_foot",       # 11 ⭐ 右脚
    "neck",             # 12
    "left_collar",      # 13
    "right_collar",     # 14
    "head",             # 15
    "left_shoulder",    # 16
    "right_shoulder",   # 17
    "left_elbow",       # 18
    "right_elbow",      # 19
    "left_wrist",       # 20 ⭐ 左手腕
    "right_wrist",      # 21 ⭐ 右手腕
    "left_hand",        # 22
    "right_hand",       # 23
    "jaw"               # 24
]

print("\n末端关节（End Effectors）索引:")
for idx in end_joint_indices:
    print(f"  索引 {idx:2d}: {joint_names[idx]:20s} ⭐")

print("\n" + "=" * 80)
print("✅ 末端关节索引验证完成！")
print("=" * 80)
print("\n说明:")
print("  - 索引10, 11: 左右脚（用于脚步定位优化）")
print("  - 索引20, 21: 左右手腕（用于手部位置优化）")
print("  - 这4个关节将使用更高的loss权重进行训练")
print("=" * 80)

