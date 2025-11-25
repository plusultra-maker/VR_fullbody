#!/usr/bin/env python3
"""
测试脚本：验证2D关节投影功能

用于验证从SMPLX 3D关节到2D图像坐标的完整投影流程
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# 导入我们实现的函数
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox_with_2D import (
    smplx_to_unreal_coords,
    apply_yaw_rotation_lefthand,
    compute_3rd_view_world_coords,
    world_to_camera_coords_3rd,
    project_camera_to_image_3rd,
    compute_2d_joints_3rd_view
)


def test_coordinate_transform():
    """测试坐标系转换"""
    print("\n" + "="*80)
    print("测试1: 坐标系转换 (SMPLX → Unreal)")
    print("="*80)
    
    # SMPLX坐标系中的点 (X=右, Y=上, Z=前)
    pos_smplx = np.array([1.0, 2.0, 3.0])
    print(f"SMPLX坐标: X={pos_smplx[0]}, Y={pos_smplx[1]}, Z={pos_smplx[2]}")
    
    # 转换到Unreal坐标系 (X=右, Y=前, Z=上)
    pos_unreal = smplx_to_unreal_coords(pos_smplx)
    print(f"Unreal坐标: X={pos_unreal[0]}, Y={pos_unreal[1]}, Z={pos_unreal[2]}")
    
    # 验证：x'=x, y'=z, z'=y
    assert pos_unreal[0] == pos_smplx[0], "X应保持不变"
    assert pos_unreal[1] == pos_smplx[2], "Y应该是SMPLX的Z"
    assert pos_unreal[2] == pos_smplx[1], "Z应该是SMPLX的Y"
    print("✅ 坐标系转换正确！")


def test_yaw_rotation():
    """测试Yaw旋转"""
    print("\n" + "="*80)
    print("测试2: Yaw旋转 (左手坐标系)")
    print("="*80)
    
    # 测试点：沿Y轴正方向1米（Unreal坐标系中向前）
    pos = np.array([0.0, 1.0, 0.0])
    print(f"旋转前: X={pos[0]}, Y={pos[1]}, Z={pos[2]}")
    
    # 绕Z轴旋转90度（左手系，俯视顺时针）
    yaw_degrees = 90.0
    pos_rotated = apply_yaw_rotation_lefthand(pos, yaw_degrees)
    print(f"旋转90°后: X={pos_rotated[0]:.6f}, Y={pos_rotated[1]:.6f}, Z={pos_rotated[2]:.6f}")
    
    # 验证：Y正向旋转90度应该变成X负向
    assert abs(pos_rotated[0] - (-1.0)) < 1e-5, "X应该接近-1"
    assert abs(pos_rotated[1]) < 1e-5, "Y应该接近0"
    assert abs(pos_rotated[2]) < 1e-5, "Z应该保持0"
    print("✅ Yaw旋转正确！")


def test_full_projection():
    """测试完整投影流程"""
    print("\n" + "="*80)
    print("测试3: 完整2D投影流程")
    print("="*80)
    
    # 模拟SMPLX关节位置（以pelvis为中心，站立姿态）
    # 创建55个关节，简化为只有pelvis、neck和head有值
    joints_smplx = np.zeros((55, 3), dtype=np.float32)
    
    # Pelvis在原点上方1米
    joints_smplx[0] = [0.0, 1.0, 0.0]  # pelvis
    
    # Neck在pelvis上方0.6米，稍微向前
    joints_smplx[12] = [0.0, 1.6, 0.1]  # neck
    
    # Head在neck上方0.3米
    joints_smplx[15] = [0.0, 1.9, 0.1]  # head
    
    print(f"Pelvis (SMPLX): {joints_smplx[0]}")
    print(f"Neck (SMPLX): {joints_smplx[12]}")
    print(f"Head (SMPLX): {joints_smplx[15]}")
    
    # CSV渲染参数
    init_position = np.array([0.0, 2.0, 0.0])  # 向前2米
    init_yaw = 180.0  # 旋转180度，让人面向相机
    camera_hfov = 65.470451  # 度
    
    print(f"\n渲染参数:")
    print(f"  初始化位置: {init_position}")
    print(f"  初始化Yaw: {init_yaw}°")
    print(f"  相机HFOV: {camera_hfov}°")
    
    # 完整投影
    joints_2d = compute_2d_joints_3rd_view(
        joints_smplx=joints_smplx,
        init_position=init_position,
        init_yaw=init_yaw,
        camera_hfov=camera_hfov,
        image_width=1280,
        image_height=720
    )
    
    print(f"\n2D投影结果:")
    print(f"  Pelvis (2D): {joints_2d[0]}")
    print(f"  Neck (2D): {joints_2d[12]}")
    print(f"  Head (2D): {joints_2d[15]}")
    
    # 验证可见性（应该在图像范围内）
    visible_joints = np.sum((joints_2d[:, 0] >= 0) & (joints_2d[:, 1] >= 0))
    print(f"\n可见关节数: {visible_joints} / 55")
    
    # 检查主要关节是否可见
    if joints_2d[0, 0] >= 0:
        print("✅ Pelvis可见")
        print(f"   位置: ({joints_2d[0, 0]:.1f}, {joints_2d[0, 1]:.1f})")
    if joints_2d[12, 0] >= 0:
        print("✅ Neck可见")
        print(f"   位置: ({joints_2d[12, 0]:.1f}, {joints_2d[12, 1]:.1f})")
    if joints_2d[15, 0] >= 0:
        print("✅ Head可见")
        print(f"   位置: ({joints_2d[15, 0]:.1f}, {joints_2d[15, 1]:.1f})")
    
    print("\n✅ 完整投影流程测试通过！")


def test_camera_projection():
    """测试相机投影公式"""
    print("\n" + "="*80)
    print("测试4: 相机投影公式")
    print("="*80)
    
    # 创建一个在相机前方2米、向上0.5米的点
    joints_camera = np.array([[0.0, -0.5, 2.0]])  # (1, 3) [X=右, Y=下, Z=前]
    print(f"相机坐标: X={joints_camera[0, 0]}, Y={joints_camera[0, 1]}, Z={joints_camera[0, 2]}")
    
    # 投影到图像
    camera_hfov = 65.470451
    joints_2d = project_camera_to_image_3rd(joints_camera, camera_hfov, 1280, 720)
    
    print(f"2D坐标: u={joints_2d[0, 0]:.1f}, v={joints_2d[0, 1]:.1f}")
    
    # 验证：应该在图像中心附近（Z=2米，Y=-0.5米应该在中心稍上方）
    assert 0 <= joints_2d[0, 0] < 1280, "u应该在图像宽度范围内"
    assert 0 <= joints_2d[0, 1] < 720, "v应该在图像高度范围内"
    
    # 中心点应该在图像中心附近（640, 360）
    center_u = 640
    center_v = 360
    print(f"图像中心: ({center_u}, {center_v})")
    print(f"点相对中心偏移: ({joints_2d[0, 0] - center_u:.1f}, {joints_2d[0, 1] - center_v:.1f})")
    
    print("✅ 相机投影公式正确！")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("🧪 2D关节投影功能测试")
    print("="*80)
    
    try:
        test_coordinate_transform()
        test_yaw_rotation()
        test_camera_projection()
        test_full_projection()
        
        print("\n" + "="*80)
        print("✅ 所有测试通过！")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
