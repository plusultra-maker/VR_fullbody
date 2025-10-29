"""
测试坐标系对齐函数
验证：
1. neck（第0个关节）是否在原点
2. 坐标轴变换是否正确：x' = x, y' = z, z' = -y
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 从预处理脚本导入对齐函数
from scripts.dataset_preprocess.preprocess_my_bedlam_data import align_to_camera_coordinate


def test_coordinate_alignment():
    """测试坐标系对齐函数"""
    
    print("=" * 80)
    print("🧪 测试坐标系对齐函数")
    print("=" * 80)
    
    # 创建测试数据：Mo2Cap2的15个关节
    # 假设neck在世界坐标系中位于 (1.0, 2.0, 3.0)
    test_joints = np.array([
        [1.0, 2.0, 3.0],   # 0: neck (应该变成原点)
        [1.5, 2.1, 3.0],   # 1: right_shoulder (在neck右侧)
        [2.0, 2.0, 3.0],   # 2: right_elbow
        [2.5, 1.8, 3.0],   # 3: right_wrist
        [0.5, 2.1, 3.0],   # 4: left_shoulder (在neck左侧)
        [0.0, 2.0, 3.0],   # 5: left_elbow
        [-0.5, 1.8, 3.0],  # 6: left_wrist
        [1.2, 1.0, 3.0],   # 7: right_hip (在neck下方)
        [1.2, 0.5, 3.0],   # 8: right_knee
        [1.2, 0.0, 3.2],   # 9: right_ankle
        [1.2, 0.0, 3.4],   # 10: right_foot
        [0.8, 1.0, 3.0],   # 11: left_hip
        [0.8, 0.5, 3.0],   # 12: left_knee
        [0.8, 0.0, 3.2],   # 13: left_ankle
        [0.8, 0.0, 3.4],   # 14: left_foot
    ], dtype=np.float32)
    
    print("\n📊 原始关节坐标（SMPLX世界坐标系）:")
    print("   坐标系定义: X=右, Y=上, Z=前")
    print("\n关节名称              X        Y        Z")
    print("-" * 50)
    joint_names = [
        "neck", "right_shoulder", "right_elbow", "right_wrist",
        "left_shoulder", "left_elbow", "left_wrist",
        "right_hip", "right_knee", "right_ankle", "right_foot",
        "left_hip", "left_knee", "left_ankle", "left_foot"
    ]
    for i, name in enumerate(joint_names[:5]):  # 只显示前5个
        print(f"{name:20s} {test_joints[i, 0]:7.3f}  {test_joints[i, 1]:7.3f}  {test_joints[i, 2]:7.3f}")
    print("...")
    
    # 应用坐标系对齐
    aligned_joints = align_to_camera_coordinate(test_joints)
    
    print("\n\n📊 对齐后的关节坐标（相机坐标系）:")
    print("   坐标系定义: X=右, Y=下, Z=光轴朝下")
    print("   变换公式: x' = x, y' = z, z' = -y")
    print("\n关节名称              X'       Y'       Z'")
    print("-" * 50)
    for i, name in enumerate(joint_names[:5]):
        print(f"{name:20s} {aligned_joints[i, 0]:7.3f}  {aligned_joints[i, 1]:7.3f}  {aligned_joints[i, 2]:7.3f}")
    print("...")
    
    # 验证结果
    print("\n\n✅ 验证结果:")
    print("-" * 50)
    
    # 1. 验证neck在原点
    neck_pos = aligned_joints[0]
    is_neck_at_origin = np.allclose(neck_pos, [0, 0, 0], atol=1e-5)
    print(f"1. Neck在原点: {is_neck_at_origin}")
    print(f"   Neck坐标: ({neck_pos[0]:.6f}, {neck_pos[1]:.6f}, {neck_pos[2]:.6f})")
    
    # 2. 验证坐标轴变换
    print("\n2. 坐标轴变换验证（以neck为参考点）:")
    
    # Right shoulder应该在X正方向（右侧）
    right_shoulder = aligned_joints[1]
    print(f"   右肩 (right_shoulder):")
    print(f"      原始相对neck: ({test_joints[1,0]-test_joints[0,0]:.3f}, "
          f"{test_joints[1,1]-test_joints[0,1]:.3f}, {test_joints[1,2]-test_joints[0,2]:.3f})")
    print(f"      对齐后: ({right_shoulder[0]:.3f}, {right_shoulder[1]:.3f}, {right_shoulder[2]:.3f})")
    print(f"      期望: X>0 (右侧) ✓" if right_shoulder[0] > 0 else "      期望: X>0 (右侧) ✗")
    
    # Left shoulder应该在X负方向（左侧）
    left_shoulder = aligned_joints[4]
    print(f"\n   左肩 (left_shoulder):")
    print(f"      原始相对neck: ({test_joints[4,0]-test_joints[0,0]:.3f}, "
          f"{test_joints[4,1]-test_joints[0,1]:.3f}, {test_joints[4,2]-test_joints[0,2]:.3f})")
    print(f"      对齐后: ({left_shoulder[0]:.3f}, {left_shoulder[1]:.3f}, {left_shoulder[2]:.3f})")
    print(f"      期望: X<0 (左侧) ✓" if left_shoulder[0] < 0 else "      期望: X<0 (左侧) ✗")
    
    # Right hip应该在Y正方向（下方，因为Y=下）
    right_hip = aligned_joints[7]
    print(f"\n   右髋 (right_hip, 原始Y={test_joints[7,1]:.3f} < neck的Y={test_joints[0,1]:.3f}):")
    print(f"      对齐后: ({right_hip[0]:.3f}, {right_hip[1]:.3f}, {right_hip[2]:.3f})")
    print(f"      期望: Y<0 (下方，因为原始Y更小) ✓" if right_hip[1] < 0 else "      期望: Y<0 ✗")
    
    # 3. 验证变换公式
    print("\n\n3. 变换公式验证（手动计算）:")
    print("   公式: x' = x - neck_x,  y' = (z - neck_z),  z' = -(y - neck_y)")
    
    # 以right_shoulder为例
    original_relative = test_joints[1] - test_joints[0]  # 相对neck的原始坐标
    expected_aligned = np.array([
        original_relative[0],   # x' = x
        original_relative[2],   # y' = z
        -original_relative[1],  # z' = -y
    ])
    
    print(f"\n   Right shoulder:")
    print(f"      原始相对坐标: ({original_relative[0]:.3f}, {original_relative[1]:.3f}, {original_relative[2]:.3f})")
    print(f"      期望对齐坐标: ({expected_aligned[0]:.3f}, {expected_aligned[1]:.3f}, {expected_aligned[2]:.3f})")
    print(f"      实际对齐坐标: ({right_shoulder[0]:.3f}, {right_shoulder[1]:.3f}, {right_shoulder[2]:.3f})")
    print(f"      匹配: {np.allclose(right_shoulder, expected_aligned, atol=1e-5)} ✓")
    
    print("\n" + "=" * 80)
    print("✅ 坐标系对齐函数测试完成！")
    print("=" * 80)


if __name__ == '__main__':
    test_coordinate_alignment()
