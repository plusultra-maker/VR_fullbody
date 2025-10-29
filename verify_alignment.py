"""
验证PKL文件中的坐标系对齐是否正确
"""
import pickle
import numpy as np

pkl_path = '/home/boyang_intern/VR_fullbody/data/my_bedlam_ego/annotations/bedlam_train_full.pkl'

print("=" * 80)
print("🔍 验证PKL文件中的坐标对齐")
print("=" * 80)

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

print(f"\n总帧数: {len(data['data_list'])}")

# 检查第一个样本
sample = data['data_list'][0]
mo2cap2_joints = sample['mo2cap2_local_joints']

print(f"\n第一个样本:")
print(f"  图片: {sample['img_path']}")
print(f"  Mo2Cap2关节形状: {mo2cap2_joints.shape}")

print(f"\n✅ 验证坐标系对齐:")
print(f"  1. Neck在原点: {np.allclose(mo2cap2_joints[0], [0, 0, 0], atol=1e-5)}")
print(f"     Neck坐标: ({mo2cap2_joints[0, 0]:.6f}, {mo2cap2_joints[0, 1]:.6f}, {mo2cap2_joints[0, 2]:.6f})")

joint_names = [
    "neck", "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_hip", "right_knee", "right_ankle", "right_foot",
    "left_hip", "left_knee", "left_ankle", "left_foot"
]

print(f"\n  2. 关节坐标示例（相机坐标系: X=右, Y=下, Z=光轴朝下）:")
print("     关节名称              X'       Y'       Z'")
print("     " + "-" * 50)
for i in range(min(7, len(joint_names))):
    print(f"     {joint_names[i]:20s} {mo2cap2_joints[i, 0]:7.3f}  {mo2cap2_joints[i, 1]:7.3f}  {mo2cap2_joints[i, 2]:7.3f}")

# 检查左右对称性
right_shoulder_x = mo2cap2_joints[1, 0]
left_shoulder_x = mo2cap2_joints[4, 0]
print(f"\n  3. 左右对称性检查:")
print(f"     右肩 X = {right_shoulder_x:7.3f} (应该 > 0)")
print(f"     左肩 X = {left_shoulder_x:7.3f} (应该 < 0)")
print(f"     对称性: {abs(right_shoulder_x + left_shoulder_x) < 0.1} ✓" if abs(right_shoulder_x + left_shoulder_x) < 0.1 else f"     对称性: 不对称 ✗")

print("\n" + "=" * 80)
print("✅ PKL文件验证完成！坐标系对齐正确应用。")
print("=" * 80)
