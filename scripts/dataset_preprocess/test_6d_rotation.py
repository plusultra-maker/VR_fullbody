#!/usr/bin/env python3
"""
测试6D连续旋转表示的转换正确性

验证：
1. 轴角 -> 旋转矩阵 -> 6D表示
2. 6D表示 -> 旋转矩阵（通过Gram-Schmidt正交化）
3. 前向转换 + 逆向转换后应该恢复原始旋转
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def axis_angle_to_rotation_matrix(axis_angle):
    """轴角 -> 旋转矩阵"""
    return R.from_rotvec(axis_angle).as_matrix()


def rotation_matrix_to_6d(rotation_matrix):
    """旋转矩阵 -> 6D表示（取前两列）"""
    col1 = rotation_matrix[:, 0]  # (3,)
    col2 = rotation_matrix[:, 1]  # (3,)
    rot_6d = np.concatenate([col1, col2], axis=0)  # (6,)
    return rot_6d


def rotation_6d_to_matrix(rot_6d):
    """
    6D表示 -> 旋转矩阵（通过Gram-Schmidt正交化）
    
    输入的6D表示是旋转矩阵的前两列 [col1, col2]
    通过Gram-Schmidt正交化恢复完整的3x3旋转矩阵
    """
    # 提取前两列
    col1 = rot_6d[:3]  # (3,)
    col2 = rot_6d[3:]  # (3,)
    
    # Gram-Schmidt正交化
    # 第一列：归一化
    x = col1 / np.linalg.norm(col1)
    
    # 第二列：正交化并归一化
    y = col2 - np.dot(x, col2) * x
    y = y / np.linalg.norm(y)
    
    # 第三列：叉乘得到
    z = np.cross(x, y)
    
    # 构建旋转矩阵
    rotation_matrix = np.stack([x, y, z], axis=1)  # (3, 3)
    return rotation_matrix


def axis_angle_to_6d(axis_angle):
    """轴角 -> 6D表示（完整流程）"""
    rotation_matrix = axis_angle_to_rotation_matrix(axis_angle)
    return rotation_matrix_to_6d(rotation_matrix)


def rotation_matrix_to_axis_angle(rotation_matrix):
    """旋转矩阵 -> 轴角"""
    return R.from_matrix(rotation_matrix).as_rotvec()


def test_single_rotation(axis_angle, description=""):
    """测试单个旋转的转换"""
    print(f"\n{'='*70}")
    print(f"测试: {description}")
    print(f"{'='*70}")
    
    print(f"原始轴角: {axis_angle}")
    
    # 前向转换：轴角 -> 6D
    rot_6d = axis_angle_to_6d(axis_angle)
    print(f"6D表示: {rot_6d}")
    
    # 逆向转换：6D -> 旋转矩阵 -> 轴角
    rot_matrix_recovered = rotation_6d_to_matrix(rot_6d)
    axis_angle_recovered = rotation_matrix_to_axis_angle(rot_matrix_recovered)
    print(f"恢复的轴角: {axis_angle_recovered}")
    
    # 检查误差
    error = np.linalg.norm(axis_angle - axis_angle_recovered)
    print(f"误差: {error:.10f}")
    
    # 验证旋转矩阵的正交性
    should_be_identity = rot_matrix_recovered @ rot_matrix_recovered.T
    orthogonality_error = np.linalg.norm(should_be_identity - np.eye(3))
    print(f"正交性误差: {orthogonality_error:.10f}")
    
    # 验证旋转矩阵的行列式为1
    det = np.linalg.det(rot_matrix_recovered)
    print(f"行列式: {det:.10f} (应该接近1.0)")
    
    if error < 1e-6 and orthogonality_error < 1e-6 and abs(det - 1.0) < 1e-6:
        print("✅ 测试通过！")
        return True
    else:
        print("❌ 测试失败！")
        return False


def test_batch_body_pose():
    """测试body_pose批量转换（21个关节）"""
    print(f"\n{'='*70}")
    print(f"测试批量转换: Body Pose (21个关节)")
    print(f"{'='*70}")
    
    # 模拟body_pose参数（21个关节 * 3维 = 63维）
    body_pose_axis_angle = np.random.randn(63).astype(np.float32) * 0.5
    
    # 批量转换为6D表示
    body_pose_6d_list = []
    for i in range(21):
        axis_angle = body_pose_axis_angle[i*3:(i+1)*3]
        rot_6d = axis_angle_to_6d(axis_angle)
        body_pose_6d_list.append(rot_6d)
    
    body_pose_6d = np.concatenate(body_pose_6d_list, axis=0)  # (126,)
    print(f"原始轴角形状: {body_pose_axis_angle.shape}")
    print(f"6D表示形状: {body_pose_6d.shape}")
    
    # 验证每个关节的转换
    all_passed = True
    max_error = 0.0
    
    for i in range(21):
        axis_angle_orig = body_pose_axis_angle[i*3:(i+1)*3]
        rot_6d = body_pose_6d[i*6:(i+1)*6]
        
        # 恢复
        rot_matrix = rotation_6d_to_matrix(rot_6d)
        axis_angle_recovered = rotation_matrix_to_axis_angle(rot_matrix)
        
        # 检查误差
        error = np.linalg.norm(axis_angle_orig - axis_angle_recovered)
        max_error = max(max_error, error)
        
        if error > 1e-6:
            print(f"❌ 关节{i}转换失败，误差: {error:.10f}")
            all_passed = False
    
    print(f"最大误差: {max_error:.10f}")
    
    if all_passed:
        print("✅ 批量转换测试通过！")
        return True
    else:
        print("❌ 批量转换测试失败！")
        return False


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("6D连续旋转表示测试套件")
    print("="*70)
    
    tests_passed = []
    
    # 测试1: 零旋转
    tests_passed.append(test_single_rotation(
        np.array([0.0, 0.0, 0.0]), 
        "零旋转"
    ))
    
    # 测试2: 绕X轴旋转90度
    tests_passed.append(test_single_rotation(
        np.array([np.pi/2, 0.0, 0.0]), 
        "绕X轴旋转90度"
    ))
    
    # 测试3: 绕Y轴旋转90度
    tests_passed.append(test_single_rotation(
        np.array([0.0, np.pi/2, 0.0]), 
        "绕Y轴旋转90度"
    ))
    
    # 测试4: 绕Z轴旋转90度
    tests_passed.append(test_single_rotation(
        np.array([0.0, 0.0, np.pi/2]), 
        "绕Z轴旋转90度"
    ))
    
    # 测试5: 随机旋转（小角度）
    tests_passed.append(test_single_rotation(
        np.random.randn(3) * 0.5, 
        "随机旋转（小角度）"
    ))
    
    # 测试6: 随机旋转（大角度）
    tests_passed.append(test_single_rotation(
        np.random.randn(3) * 2.0, 
        "随机旋转（大角度）"
    ))
    
    # 测试7: 接近±π的旋转（轴角的不连续点）
    tests_passed.append(test_single_rotation(
        np.array([np.pi - 0.01, 0.0, 0.0]), 
        "接近+π的旋转（轴角不连续点）"
    ))
    
    tests_passed.append(test_single_rotation(
        np.array([-np.pi + 0.01, 0.0, 0.0]), 
        "接近-π的旋转（轴角不连续点）"
    ))
    
    # 测试8: 批量转换（Body Pose）
    tests_passed.append(test_batch_body_pose())
    
    # 总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    total_tests = len(tests_passed)
    passed_tests = sum(tests_passed)
    print(f"总测试数: {total_tests}")
    print(f"通过: {passed_tests}")
    print(f"失败: {total_tests - passed_tests}")
    
    if all(tests_passed):
        print("\n🎉 所有测试通过！6D旋转表示实现正确！")
    else:
        print("\n⚠️  部分测试失败，请检查实现！")


if __name__ == "__main__":
    main()
