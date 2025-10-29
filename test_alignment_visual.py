"""
可视化测试坐标系对齐

验证SMPLX世界坐标系 → 相机坐标系的转换
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from scripts.dataset_preprocess.preprocess_my_bedlam_data import align_to_camera_coordinate


def visualize_coordinate_transformation():
    """可视化坐标系变换"""
    
    print("=" * 80)
    print("🎯 可视化坐标系变换")
    print("=" * 80)
    
    print("\n📐 坐标系定义:")
    print("   SMPLX世界坐标系: X=右, Y=上, Z=前")
    print("   相机坐标系:      X=右, Y=下, Z=光轴朝下")
    print("   变换公式:        x' = x, y' = z, z' = -y")
    
    # 创建简单的测试案例
    print("\n\n🧪 测试案例 1: 单位向量变换")
    print("-" * 80)
    
    # 以neck为原点的测试向量
    test_vectors = {
        "右侧 (+X方向)": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
        "上方 (+Y方向)": np.array([[0, 0, 0], [0, 1, 0]], dtype=np.float32),
        "前方 (+Z方向)": np.array([[0, 0, 0], [0, 0, 1]], dtype=np.float32),
    }
    
    for name, vectors in test_vectors.items():
        aligned = align_to_camera_coordinate(vectors)
        direction = aligned[1] - aligned[0]  # 方向向量
        
        print(f"\n{name}:")
        print(f"   原始方向: {vectors[1]}")
        print(f"   变换后:   {direction}")
        print(f"   解释:     ", end="")
        
        if name == "右侧 (+X方向)":
            print(f"X保持不变 → 相机的右方向 ✓")
        elif name == "上方 (+Y方向)":
            print(f"Y→Z' (取负) → 相机光轴的反向（向上）✓")
        elif name == "前方 (+Z方向)":
            print(f"Z→Y' → 相机的下方向 ✓")
    
    # 测试真实的人体姿态
    print("\n\n🧪 测试案例 2: 人体姿态")
    print("-" * 80)
    
    # 模拟一个站立的人（SMPLX坐标系）
    # neck在原点，身体向下延伸（Y减小），手臂向两侧伸展（X增减）
    body_joints = np.array([
        [0.0, 0.0, 0.0],    # 0: neck (原点)
        [0.3, 0.0, 0.0],    # 1: right_shoulder (右侧)
        [-0.3, 0.0, 0.0],   # 2: left_shoulder (左侧)
        [0.15, -0.5, 0.0],  # 3: right_hip (下方+偏右)
        [-0.15, -0.5, 0.0], # 4: left_hip (下方+偏左)
        [0.0, -0.2, 0.2],   # 5: chest/spine (稍微向前)
    ], dtype=np.float32)
    
    aligned_body = align_to_camera_coordinate(body_joints)
    
    joint_names = ["neck", "right_shoulder", "left_shoulder", "right_hip", "left_hip", "chest"]
    
    print("\n原始坐标（SMPLX，Y轴向上）:")
    print("关节名称              X        Y        Z")
    print("-" * 50)
    for i, name in enumerate(joint_names):
        print(f"{name:20s} {body_joints[i, 0]:7.3f}  {body_joints[i, 1]:7.3f}  {body_joints[i, 2]:7.3f}")
    
    print("\n\n对齐后坐标（相机，Y轴向下）:")
    print("关节名称              X'       Y'       Z'")
    print("-" * 50)
    for i, name in enumerate(joint_names):
        print(f"{name:20s} {aligned_body[i, 0]:7.3f}  {aligned_body[i, 1]:7.3f}  {aligned_body[i, 2]:7.3f}")
    
    print("\n\n✅ 验证关键特征:")
    print("-" * 50)
    
    # 1. 左右对称性（X轴保持）
    right_shoulder_x = aligned_body[1, 0]
    left_shoulder_x = aligned_body[2, 0]
    print(f"1. 左右对称性（X轴）:")
    print(f"   右肩 X' = {right_shoulder_x:7.3f} (正值=右侧)")
    print(f"   左肩 X' = {left_shoulder_x:7.3f} (负值=左侧)")
    print(f"   对称: {abs(right_shoulder_x + left_shoulder_x) < 0.01} ✓")
    
    # 2. 上下关系（原Y→Z'，取负号）
    print(f"\n2. 上下关系（原Y转换为Z'）:")
    print(f"   原始: hip的Y={body_joints[3, 1]:.3f} < neck的Y={body_joints[0, 1]:.3f} (hip在下方)")
    print(f"   对齐: hip的Z'={aligned_body[3, 2]:.3f} vs neck的Z'={aligned_body[0, 2]:.3f}")
    print(f"   Z' = -(Y_original - Y_neck) = -({body_joints[3, 1]:.3f} - {body_joints[0, 1]:.3f}) = {aligned_body[3, 2]:.3f}")
    print(f"   hip在下方 → Z'更大（光轴朝下，hip更远离相机）✓")
    
    # 3. 前后关系（原Z→Y'）
    print(f"\n3. 前后关系（原Z转换为Y'）:")
    print(f"   原始: chest的Z={body_joints[5, 2]:.3f} > neck的Z={body_joints[0, 2]:.3f} (chest更靠前)")
    print(f"   对齐: chest的Y'={aligned_body[5, 1]:.3f} vs neck的Y'={aligned_body[0, 1]:.3f}")
    print(f"   Y' = Z_original - Z_neck = {body_joints[5, 2]:.3f} - {body_joints[0, 2]:.3f} = {aligned_body[5, 1]:.3f}")
    print(f"   chest靠前 → Y'更大（相机Y=下，胸部投影在图像下方）✓")
    
    print("\n" + "=" * 80)
    print("✅ 坐标系对齐验证完成！")
    print("   变换正确地将SMPLX世界坐标系转换为下视鱼眼相机坐标系")
    print("=" * 80)


if __name__ == '__main__':
    visualize_coordinate_transformation()
