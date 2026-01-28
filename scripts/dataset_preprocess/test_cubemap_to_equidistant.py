#!/usr/bin/env python3
"""
测试脚本：验证从 Cubemap 直接转换到 Equidistant Fisheye 的正确性

这个脚本会：
1. 创建合成的 cubemap 测试图像（带网格和方向标记）
2. 直接计算 Equidistant fisheye 投影
3. 可视化结果并验证正确性

用法：
    python test_cubemap_to_equidistant.py
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path

# ============================================================================
# Equidistant Fisheye 参数（与 convert_fov_to_equidistant.py 保持一致）
# ============================================================================
FISHEYE_SIZE = 1024         # 输出 fisheye 图像尺寸
FISHEYE_F = 326.0           # 焦距
FISHEYE_FOV = np.pi         # 180° 视场角


def create_test_cubemap_faces(face_size=512):
    """
    创建测试用的 cubemap 6 个面
    
    每个面使用不同的颜色和网格，方便验证映射正确性
    
    Returns:
        dict: {'front': img, 'back': img, 'left': img, 'right': img, 'up': img, 'down': img}
    """
    faces = {}
    
    # 每个面的颜色和标签
    face_configs = {
        'front':  {'color': (200, 100, 100), 'label': 'FRONT (Z+)'},   # 蓝色调
        'back':   {'color': (100, 100, 200), 'label': 'BACK (Z-)'},    # 红色调
        'left':   {'color': (100, 200, 100), 'label': 'LEFT (X-)'},    # 绿色调
        'right':  {'color': (200, 200, 100), 'label': 'RIGHT (X+)'},   # 青色调
        'up':     {'color': (200, 100, 200), 'label': 'UP (Y-)'},      # 紫色调
        'down':   {'color': (100, 200, 200), 'label': 'DOWN (Y+)'},    # 黄色调
    }
    
    for face_name, config in face_configs.items():
        # 创建纯色背景
        img = np.full((face_size, face_size, 3), config['color'], dtype=np.uint8)
        
        # 添加网格线
        grid_spacing = face_size // 8
        for i in range(0, face_size, grid_spacing):
            cv2.line(img, (i, 0), (i, face_size), (50, 50, 50), 1)
            cv2.line(img, (0, i), (face_size, i), (50, 50, 50), 1)
        
        # 添加对角线
        cv2.line(img, (0, 0), (face_size, face_size), (255, 255, 255), 2)
        cv2.line(img, (face_size, 0), (0, face_size), (255, 255, 255), 2)
        
        # 添加中心十字
        center = face_size // 2
        cv2.line(img, (center - 50, center), (center + 50, center), (0, 0, 0), 3)
        cv2.line(img, (center, center - 50), (center, center + 50), (0, 0, 0), 3)
        
        # 添加文字标签
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(config['label'], font, 1.0, 2)[0]
        text_x = (face_size - text_size[0]) // 2
        text_y = (face_size + text_size[1]) // 2
        cv2.putText(img, config['label'], (text_x, text_y), font, 1.0, (255, 255, 255), 2)
        
        # 添加边框
        cv2.rectangle(img, (0, 0), (face_size-1, face_size-1), (255, 255, 255), 3)
        
        faces[face_name] = img
    
    return faces


def sample_cubemap(cube_faces, direction):
    """
    从 cubemap 采样给定方向的颜色
    
    Args:
        cube_faces: dict of 6 face images
        direction: (N, 3) array of unit vectors [x, y, z]
        
    Returns:
        (N, 3) array of BGR colors
    
    坐标系约定（与原代码一致）：
    - front: +Z 方向
    - back: -Z 方向
    - left: -X 方向
    - right: +X 方向
    - up: -Y 方向 (向上)
    - down: +Y 方向 (向下)
    """
    x = direction[:, 0]
    y = direction[:, 1]
    z = direction[:, 2]
    
    # 计算每个方向对应的面
    abs_x = np.abs(x)
    abs_y = np.abs(y)
    abs_z = np.abs(z)
    
    # 确定主轴
    max_axis = np.argmax(np.stack([abs_x, abs_y, abs_z], axis=1), axis=1)
    
    # 初始化结果
    N = len(direction)
    colors = np.zeros((N, 3), dtype=np.uint8)
    
    face_size = list(cube_faces.values())[0].shape[0]
    
    for i in range(N):
        if max_axis[i] == 0:  # X 轴主导
            if x[i] > 0:  # right (+X)
                face = cube_faces['right']
                u = -z[i] / abs_x[i]  # [-1, 1]
                v = y[i] / abs_x[i]   # [-1, 1]
            else:  # left (-X)
                face = cube_faces['left']
                u = z[i] / abs_x[i]
                v = y[i] / abs_x[i]
        elif max_axis[i] == 1:  # Y 轴主导
            if y[i] > 0:  # down (+Y)
                face = cube_faces['down']
                u = x[i] / abs_y[i]
                v = z[i] / abs_y[i]
            else:  # up (-Y)
                face = cube_faces['up']
                u = x[i] / abs_y[i]
                v = -z[i] / abs_y[i]
        else:  # Z 轴主导
            if z[i] > 0:  # front (+Z)
                face = cube_faces['front']
                u = x[i] / abs_z[i]
                v = y[i] / abs_z[i]
            else:  # back (-Z)
                face = cube_faces['back']
                u = -x[i] / abs_z[i]
                v = y[i] / abs_z[i]
        
        # 将 [-1, 1] 映射到像素坐标
        px = int((u + 1) * 0.5 * (face_size - 1))
        py = int((v + 1) * 0.5 * (face_size - 1))
        
        # 裁剪到有效范围
        px = np.clip(px, 0, face_size - 1)
        py = np.clip(py, 0, face_size - 1)
        
        colors[i] = face[py, px]
    
    return colors


def sample_cubemap_vectorized(cube_faces, directions):
    """
    向量化版本的 cubemap 采样（更高效）
    
    Args:
        cube_faces: dict of 6 face images
        directions: (N, 3) array of unit vectors [x, y, z]
        
    Returns:
        (N, 3) array of BGR colors
    """
    x = directions[:, 0]
    y = directions[:, 1]
    z = directions[:, 2]
    
    abs_x = np.abs(x)
    abs_y = np.abs(y)
    abs_z = np.abs(z)
    
    # 找到主轴
    max_val = np.maximum(np.maximum(abs_x, abs_y), abs_z)
    
    face_size = list(cube_faces.values())[0].shape[0]
    N = len(directions)
    colors = np.zeros((N, 3), dtype=np.uint8)
    
    # 处理每个面
    # Front (+Z)
    mask = (abs_z >= abs_x) & (abs_z >= abs_y) & (z > 0)
    if np.any(mask):
        u = x[mask] / abs_z[mask]
        v = y[mask] / abs_z[mask]
        px = np.clip(((u + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        py = np.clip(((v + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        colors[mask] = cube_faces['front'][py, px]
    
    # Back (-Z)
    mask = (abs_z >= abs_x) & (abs_z >= abs_y) & (z <= 0)
    if np.any(mask):
        u = -x[mask] / abs_z[mask]
        v = y[mask] / abs_z[mask]
        px = np.clip(((u + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        py = np.clip(((v + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        colors[mask] = cube_faces['back'][py, px]
    
    # Right (+X)
    mask = (abs_x > abs_y) & (abs_x > abs_z) & (x > 0)
    if np.any(mask):
        u = -z[mask] / abs_x[mask]
        v = y[mask] / abs_x[mask]
        px = np.clip(((u + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        py = np.clip(((v + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        colors[mask] = cube_faces['right'][py, px]
    
    # Left (-X)
    mask = (abs_x > abs_y) & (abs_x > abs_z) & (x <= 0)
    if np.any(mask):
        u = z[mask] / abs_x[mask]
        v = y[mask] / abs_x[mask]
        px = np.clip(((u + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        py = np.clip(((v + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        colors[mask] = cube_faces['left'][py, px]
    
    # Up (-Y)
    mask = (abs_y > abs_x) & (abs_y > abs_z) & (y <= 0)
    if np.any(mask):
        u = x[mask] / abs_y[mask]
        v = -z[mask] / abs_y[mask]
        px = np.clip(((u + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        py = np.clip(((v + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        colors[mask] = cube_faces['up'][py, px]
    
    # Down (+Y)
    mask = (abs_y > abs_x) & (abs_y > abs_z) & (y > 0)
    if np.any(mask):
        u = x[mask] / abs_y[mask]
        v = z[mask] / abs_y[mask]
        px = np.clip(((u + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        py = np.clip(((v + 1) * 0.5 * (face_size - 1)).astype(int), 0, face_size - 1)
        colors[mask] = cube_faces['down'][py, px]
    
    return colors


def cubemap_to_equidistant_fisheye(cube_faces, output_size=1024, f=326.0):
    """
    直接从 cubemap 转换到 Equidistant fisheye 图像
    
    Equidistant 投影公式：r = f * theta
    其中 theta 是与光轴（+Z 方向）的夹角
    
    Args:
        cube_faces: dict of 6 face images
        output_size: 输出 fisheye 图像尺寸
        f: 焦距
        
    Returns:
        fisheye 图像 (output_size, output_size, 3)
    """
    cx = cy = output_size / 2.0
    
    # 创建输出图像的像素坐标网格
    u = np.arange(output_size, dtype=np.float32)
    v = np.arange(output_size, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # 计算每个像素到中心的距离和方位角
    dx = u_grid - cx
    dy = v_grid - cy
    r = np.sqrt(dx**2 + dy**2)
    phi = np.arctan2(dy, dx)
    
    # Equidistant 投影的逆变换：theta = r / f
    theta = r / f
    
    # 只处理有效区域（theta <= π/2，即 90° 视场角 = 180° FOV）
    valid_mask = theta <= np.pi / 2
    
    # 从球面坐标转换到笛卡尔坐标（3D 方向向量）
    # 注意：这里 theta 是与 +Z 轴的夹角，phi 是 XY 平面上的方位角
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    # 3D 方向向量
    dir_x = sin_theta * np.cos(phi)
    dir_y = sin_theta * np.sin(phi)
    dir_z = cos_theta
    
    # 重塑为 (N, 3) 数组
    directions = np.stack([dir_x.flatten(), dir_y.flatten(), dir_z.flatten()], axis=1)
    
    # 从 cubemap 采样
    colors = sample_cubemap_vectorized(cube_faces, directions)
    
    # 重塑为图像
    fisheye = colors.reshape(output_size, output_size, 3)
    
    # 将无效区域设为黑色
    fisheye[~valid_mask] = 0
    
    return fisheye


def apply_rotation(directions, roll=0, pitch=0, yaw=0):
    """
    对方向向量应用旋转（角度制）
    
    Args:
        directions: (N, 3) array of direction vectors
        roll, pitch, yaw: 旋转角度（度）
        
    Returns:
        rotated directions (N, 3)
    """
    # 转换为弧度
    roll_rad = np.radians(roll)
    pitch_rad = np.radians(pitch)
    yaw_rad = np.radians(yaw)
    
    # 旋转矩阵
    # Roll (around Z)
    Rz = np.array([
        [np.cos(roll_rad), -np.sin(roll_rad), 0],
        [np.sin(roll_rad), np.cos(roll_rad), 0],
        [0, 0, 1]
    ])
    
    # Pitch (around X)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        [0, np.sin(pitch_rad), np.cos(pitch_rad)]
    ])
    
    # Yaw (around Y)
    Ry = np.array([
        [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
        [0, 1, 0],
        [-np.sin(yaw_rad), 0, np.cos(yaw_rad)]
    ])
    
    # 组合旋转
    R = Rz @ Ry @ Rx
    
    return directions @ R.T


def cubemap_to_equidistant_fisheye_with_rotation(cube_faces, output_size=1024, f=326.0,
                                                   roll=0, pitch=0, yaw=225,
                                                   flip_horizontal=True):
    """
    直接从 cubemap 转换到 Equidistant fisheye 图像（带旋转）
    
    为了与原有 omnicv FOV 转换结果对齐，需要应用相同的旋转和翻转
    
    原代码使用的参数：
    - angles=(0, 0, 225)  对应 (roll, pitch, yaw)
    - 最后水平翻转
    
    Args:
        cube_faces: dict of 6 face images
        output_size: 输出 fisheye 图像尺寸
        f: 焦距
        roll, pitch, yaw: 相机旋转角度（度）
        flip_horizontal: 是否水平翻转
        
    Returns:
        fisheye 图像 (output_size, output_size, 3)
    """
    cx = cy = output_size / 2.0
    
    # 创建输出图像的像素坐标网格
    u = np.arange(output_size, dtype=np.float32)
    v = np.arange(output_size, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # 计算每个像素到中心的距离和方位角
    dx = u_grid - cx
    dy = v_grid - cy
    r = np.sqrt(dx**2 + dy**2)
    phi = np.arctan2(dy, dx)
    
    # Equidistant 投影的逆变换：theta = r / f
    theta = r / f
    
    # 只处理有效区域
    valid_mask = theta <= np.pi / 2
    
    # 从球面坐标转换到笛卡尔坐标
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    dir_x = sin_theta * np.cos(phi)
    dir_y = sin_theta * np.sin(phi)
    dir_z = cos_theta
    
    # 重塑为 (N, 3) 数组
    directions = np.stack([dir_x.flatten(), dir_y.flatten(), dir_z.flatten()], axis=1)
    
    # 应用旋转
    if roll != 0 or pitch != 0 or yaw != 0:
        directions = apply_rotation(directions, roll, pitch, yaw)
    
    # 从 cubemap 采样
    colors = sample_cubemap_vectorized(cube_faces, directions)
    
    # 重塑为图像
    fisheye = colors.reshape(output_size, output_size, 3)
    
    # 将无效区域设为黑色
    fisheye[~valid_mask] = 0
    
    # 水平翻转
    if flip_horizontal:
        fisheye = cv2.flip(fisheye, 1)
    
    return fisheye


def save_test_cubemap(cube_faces, output_dir):
    """保存测试 cubemap 到文件夹结构（模拟真实数据）"""
    output_dir = Path(output_dir)
    
    # 创建模拟的文件夹结构
    seq_num = "000000"
    frame_num = "000000"
    
    for view_name, img in cube_faces.items():
        view_dir = output_dir / f"seq_{seq_num}_pov_{view_name}"
        view_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存图像
        img_path = view_dir / f"frame_{frame_num}.png"
        cv2.imwrite(str(img_path), img)
        print(f"  Saved: {img_path}")
    
    return seq_num


def main():
    """主测试函数"""
    print("=" * 60)
    print("Cubemap to Equidistant Fisheye 转换测试")
    print("=" * 60)
    
    # 输出目录
    test_dir = Path("/home/boyang_intern/VR_fullbody/test_cubemap_to_fisheye")
    output_dir = test_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 创建测试 cubemap
    print("\n[1] 创建测试 cubemap 图像...")
    cube_faces = create_test_cubemap_faces(face_size=512)
    
    # 保存 cubemap 面
    for name, img in cube_faces.items():
        cv2.imwrite(str(output_dir / f"cubemap_{name}.png"), img)
    print(f"  已保存 6 个 cubemap 面到 {output_dir}")
    
    # 保存模拟的文件夹结构
    print("\n[2] 创建模拟的文件夹结构...")
    png_dir = test_dir / "png"
    save_test_cubemap(cube_faces, png_dir)
    
    # 2. 直接转换（无旋转）
    print("\n[3] 转换为 Equidistant fisheye（无旋转）...")
    fisheye_no_rot = cubemap_to_equidistant_fisheye(cube_faces, output_size=1024, f=326.0)
    cv2.imwrite(str(output_dir / "fisheye_equidistant_no_rotation.png"), fisheye_no_rot)
    print(f"  已保存: fisheye_equidistant_no_rotation.png")
    
    # 3. 带旋转转换（模拟原有代码）
    print("\n[4] 转换为 Equidistant fisheye（带旋转 yaw=225°）...")
    fisheye_with_rot = cubemap_to_equidistant_fisheye_with_rotation(
        cube_faces, output_size=1024, f=326.0,
        roll=0, pitch=0, yaw=225,
        flip_horizontal=True
    )
    cv2.imwrite(str(output_dir / "fisheye_equidistant_with_rotation.png"), fisheye_with_rot)
    print(f"  已保存: fisheye_equidistant_with_rotation.png")
    
    # 4. 测试不同旋转角度
    print("\n[5] 测试不同旋转配置...")
    test_rotations = [
        (0, 0, 0, False, "no_rot_no_flip"),
        (0, 0, 0, True, "no_rot_flip"),
        (0, 0, 225, False, "yaw225_no_flip"),
        (0, 0, 225, True, "yaw225_flip"),
    ]
    
    for roll, pitch, yaw, flip, name in test_rotations:
        fisheye = cubemap_to_equidistant_fisheye_with_rotation(
            cube_faces, output_size=1024, f=326.0,
            roll=roll, pitch=pitch, yaw=yaw,
            flip_horizontal=flip
        )
        filename = f"fisheye_test_{name}.png"
        cv2.imwrite(str(output_dir / filename), fisheye)
        print(f"  已保存: {filename}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print(f"结果保存在: {output_dir}")
    print("=" * 60)
    
    # 返回用于进一步分析
    return cube_faces, fisheye_no_rot, fisheye_with_rot


if __name__ == "__main__":
    main()
