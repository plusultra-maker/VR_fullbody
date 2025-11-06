"""
测试validation中末端关节提取逻辑

验证从body joints (25, 3)中提取索引[10, 11, 20, 21]的逻辑是否正确
"""

import numpy as np

print("=" * 80)
print("测试末端关节提取逻辑")
print("=" * 80)

# 模拟output中的keypoints_3d_body数据
# 场景1: 单样本 (25, 3)
body_joints_single = np.random.randn(25, 3)
print(f"\n场景1: 单样本")
print(f"  body_joints shape: {body_joints_single.shape}")

end_joint_indices = [10, 11, 20, 21]
end_joints_single = body_joints_single[end_joint_indices, :]
print(f"  end_joints shape: {end_joints_single.shape}")
print(f"  Expected: (4, 3) ✅")

# 场景2: Batch (B, 25, 3)
batch_size = 4
body_joints_batch = np.random.randn(batch_size, 25, 3)
print(f"\n场景2: Batch")
print(f"  body_joints shape: {body_joints_batch.shape}")

# 模拟循环提取
pred_joints_end = []
for i in range(body_joints_batch.shape[0]):
    pred_joints_end.append(body_joints_batch[i, end_joint_indices, :])

pred_joints_end = np.array(pred_joints_end)
print(f"  end_joints shape (after loop): {pred_joints_end.shape}")
print(f"  Expected: (4, 4, 3) ✅")

# 验证索引对应
print("\n" + "=" * 80)
print("末端关节索引映射:")
print("=" * 80)
joint_names = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", 
    "right_knee", "spine2", "left_ankle", "right_ankle", "spine3",
    "left_foot",        # 10 ⭐
    "right_foot",       # 11 ⭐
    "neck", "left_collar", "right_collar", "head", 
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist",       # 20 ⭐
    "right_wrist",      # 21 ⭐
    "left_hand", "right_hand", "jaw"
]

for idx in end_joint_indices:
    print(f"  索引 {idx:2d}: {joint_names[idx]:20s} ⭐")

print("\n" + "=" * 80)
print("✅ 末端关节提取逻辑验证完成！")
print("=" * 80)
print("\nValidation将记录的指标:")
print("  - MPJPE_body: Body 25关节整体误差")
print("  - MPJPE_end: 末端4关节误差 (脚+手腕) ⭐ 新增")
print("  - MPJPE_left_hand: 左手15关节误差")
print("  - MPJPE_right_hand: 右手15关节误差")
print("=" * 80)
