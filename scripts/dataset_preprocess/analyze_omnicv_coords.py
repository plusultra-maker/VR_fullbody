#!/usr/bin/env python3
"""
深入分析omnicv的FOV模型和坐标系

目的：找出omnicv使用的确切坐标变换和投影公式
"""

import numpy as np
import cv2
import sys
from pathlib import Path

try:
    import py360convert
    from omnicv import fisheyeImgConv
    HAS_OMNICV = True
except ImportError as e:
    print(f"Warning: {e}")
    HAS_OMNICV = False

# 配置
EQUI_HEIGHT = 1024
EQUI_WIDTH = 2048
FISHEYE_OUT_SHAPE = (1024, 1024)
FISHEYE_F = 326
FISHEYE_W = 1.0
FISHEYE_ANGLES = (0, 0, 225)
CUBE_SIZE = 512


def create_simple_test():
    """创建简单的测试：在down面中心放一个红点"""
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    # 在Down面中心放一个大的红点
    cv2.circle(cube_faces['D'], (CUBE_SIZE//2, CUBE_SIZE//2), 20, (0, 0, 255), -1)
    
    # 在Front面中心放一个绿点
    cv2.circle(cube_faces['F'], (CUBE_SIZE//2, CUBE_SIZE//2), 20, (0, 255, 0), -1)
    
    # 在不同位置放更多标记
    # Down面 - 右侧（+X方向）放蓝点
    cv2.circle(cube_faces['D'], (CUBE_SIZE//2 + 150, CUBE_SIZE//2), 15, (255, 0, 0), -1)
    
    # Down面 - 下侧（+Z方向，即forward）放黄点
    cv2.circle(cube_faces['D'], (CUBE_SIZE//2, CUBE_SIZE//2 + 150), 15, (0, 255, 255), -1)
    
    return cube_faces


def find_color_center(img, color, tolerance=30):
    """找到指定颜色的中心"""
    lower = np.array([max(0, c - tolerance) for c in color])
    upper = np.array([min(255, c + tolerance) for c in color])
    mask = cv2.inRange(img, lower, upper)
    coords = np.column_stack(np.where(mask > 0))
    if len(coords) == 0:
        return None
    return (np.mean(coords[:, 1]), np.mean(coords[:, 0]))  # (x, y)


def analyze_omnicv_coordinate_system():
    """分析omnicv的坐标系"""
    if not HAS_OMNICV:
        print("omnicv not installed")
        return
    
    print("=" * 80)
    print("分析omnicv坐标系和投影公式")
    print("=" * 80)
    
    # 创建测试cubemap
    cube_faces = create_simple_test()
    
    # 转换为equirectangular
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    # 测试不同的FISHEYE_ANGLES
    test_angles = [
        (0, 0, 0),
        (0, 0, 90),
        (0, 0, 180),
        (0, 0, 225),
        (0, 0, 270),
        (0, 90, 0),
        (0, -90, 0),
        (90, 0, 0),
    ]
    
    mapper = fisheyeImgConv()
    
    output_dir = Path("data/bedlam_dual/fisheye_verification/angle_tests")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n测试不同角度下各颜色标记的位置：")
    print("-" * 100)
    print(f"{'Angles (r,p,y)':<20} {'Red(D_center)':<25} {'Green(F_center)':<25} {'Blue(D_right)':<25} {'Yellow(D_fwd)':<25}")
    print("-" * 100)
    
    for angles in test_angles:
        fisheye = mapper.equirect2Fisheye_FOV(
            equi_img,
            outShape=FISHEYE_OUT_SHAPE,
            f=FISHEYE_F,
            w_=FISHEYE_W,
            angles=angles
        )
        
        # 查找各颜色位置
        red_pos = find_color_center(fisheye, (0, 0, 255))
        green_pos = find_color_center(fisheye, (0, 255, 0))
        blue_pos = find_color_center(fisheye, (255, 0, 0))
        yellow_pos = find_color_center(fisheye, (0, 255, 255))
        
        def fmt_pos(pos):
            if pos is None:
                return "Not visible"
            return f"({pos[0]:.1f}, {pos[1]:.1f})"
        
        print(f"{str(angles):<20} {fmt_pos(red_pos):<25} {fmt_pos(green_pos):<25} {fmt_pos(blue_pos):<25} {fmt_pos(yellow_pos):<25}")
        
        # 保存图像
        cv2.imwrite(str(output_dir / f"angles_{angles[0]}_{angles[1]}_{angles[2]}.png"), fisheye)
    
    print("-" * 100)
    
    # 重点分析(0, 0, 225)这个角度
    print("\n\n详细分析 FISHEYE_ANGLES = (0, 0, 225):")
    print("=" * 80)
    
    fisheye_225 = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, 0, 225)
    )
    
    # 水平翻转
    fisheye_225_flipped = cv2.flip(fisheye_225, 1)
    
    cv2.imwrite(str(output_dir / "angles_0_0_225_no_flip.png"), fisheye_225)
    cv2.imwrite(str(output_dir / "angles_0_0_225_with_flip.png"), fisheye_225_flipped)
    
    print("\n未翻转:")
    red_pos = find_color_center(fisheye_225, (0, 0, 255))
    green_pos = find_color_center(fisheye_225, (0, 255, 0))
    blue_pos = find_color_center(fisheye_225, (255, 0, 0))
    yellow_pos = find_color_center(fisheye_225, (0, 255, 255))
    
    print(f"  Red (D_center): {red_pos}")
    print(f"  Green (F_center): {green_pos}")
    print(f"  Blue (D_+X): {blue_pos}")
    print(f"  Yellow (D_+Z): {yellow_pos}")
    
    # 计算距中心的距离和角度
    cx, cy = 512, 512
    if red_pos:
        dx, dy = red_pos[0] - cx, red_pos[1] - cy
        r = np.sqrt(dx**2 + dy**2)
        angle = np.degrees(np.arctan2(dy, dx))
        print(f"  -> Red距中心: r={r:.1f}px, angle={angle:.1f}°")
    
    print("\n翻转后:")
    red_pos_f = find_color_center(fisheye_225_flipped, (0, 0, 255))
    green_pos_f = find_color_center(fisheye_225_flipped, (0, 255, 0))
    blue_pos_f = find_color_center(fisheye_225_flipped, (255, 0, 0))
    yellow_pos_f = find_color_center(fisheye_225_flipped, (0, 255, 255))
    
    print(f"  Red (D_center): {red_pos_f}")
    print(f"  Green (F_center): {green_pos_f}")
    print(f"  Blue (D_+X): {blue_pos_f}")
    print(f"  Yellow (D_+Z): {yellow_pos_f}")
    
    if red_pos_f:
        dx, dy = red_pos_f[0] - cx, red_pos_f[1] - cy
        r = np.sqrt(dx**2 + dy**2)
        angle = np.degrees(np.arctan2(dy, dx))
        print(f"  -> Red距中心: r={r:.1f}px, angle={angle:.1f}°")
    
    # 分析：Down面中心点应该对应什么方向？
    print("\n\n坐标系分析:")
    print("=" * 80)
    print("Cubemap Down面(D): 相机朝-Y方向看")
    print("  - Down面中心 = (0, -1, 0) 方向 (py360convert约定)")
    print("  - Down面+X = 世界+X")
    print("  - Down面+Y = 世界+Z")
    print()
    print("omnicv的角度约定 angles=(roll, pitch, yaw):")
    print("  - 默认相机看向+Z")
    print("  - yaw=225° 表示绕Y轴旋转225°")
    print()
    print("期望的fisheye相机:")
    print("  - 看向-Y (即Head的向下方向)")
    print("  - 需要pitch=-90° (从+Z旋转到-Y)")


def reverse_engineer_projection():
    """逆向工程omnicv的投影公式"""
    if not HAS_OMNICV:
        return
    
    print("\n\n" + "=" * 80)
    print("逆向工程投影公式")
    print("=" * 80)
    
    # 创建简单测试点
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    # 在Down面的已知位置放置标记
    # 测试不同距离中心的点
    test_points = []
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    
    for i, offset in enumerate([0, 50, 100, 150, 200]):
        px = CUBE_SIZE//2 + offset
        py = CUBE_SIZE//2
        cv2.circle(cube_faces['D'], (px, py), 10, colors[i], -1)
        
        # 计算这个像素对应的3D方向
        # Down面中心是(0, -1, 0)
        # 像素偏移对应的方向变化
        nx = (px - CUBE_SIZE/2) / (CUBE_SIZE/2)  # 归一化 [-1, 1]
        ny = (py - CUBE_SIZE/2) / (CUBE_SIZE/2)
        
        # Down面的映射: X_world = X_img, Y_world = -1 (fixed), Z_world = Y_img
        direction = np.array([nx, -1, ny])
        direction = direction / np.linalg.norm(direction)
        
        # 计算与-Y轴的夹角
        theta = np.arccos(np.clip(-direction[1], -1, 1))  # -Y方向
        theta_deg = np.degrees(theta)
        
        test_points.append({
            'offset': offset,
            'color': colors[i],
            'direction': direction,
            'theta_deg': theta_deg
        })
    
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    # 使用angles=(0, -90, 0)让相机看向-Y
    mapper = fisheyeImgConv()
    fisheye = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, -90, 0)  # pitch=-90让相机从+Z转到-Y
    )
    
    output_dir = Path("data/bedlam_dual/fisheye_verification")
    cv2.imwrite(str(output_dir / "test_pitch_minus90.png"), fisheye)
    
    print("\n使用 angles=(0, -90, 0) 测试:")
    print("-" * 80)
    print(f"{'Offset':<10} {'Color':<20} {'θ (deg)':<12} {'实际位置':<20} {'实际r':<10}")
    print("-" * 80)
    
    cx, cy = 512, 512
    
    for pt in test_points:
        pos = find_color_center(fisheye, pt['color'])
        if pos:
            r = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            print(f"{pt['offset']:<10} {str(pt['color']):<20} {pt['theta_deg']:<12.1f} ({pos[0]:.1f}, {pos[1]:.1f})    {r:.1f}")
        else:
            print(f"{pt['offset']:<10} {str(pt['color']):<20} {pt['theta_deg']:<12.1f} Not found")
    
    print("\n理论计算 (Equidistant r=f*θ, f=326):")
    for pt in test_points:
        theta_rad = np.radians(pt['theta_deg'])
        r_theory = FISHEYE_F * theta_rad
        print(f"  θ={pt['theta_deg']:.1f}° -> r_theory={r_theory:.1f}")


def test_correct_projection():
    """测试正确的投影配置"""
    if not HAS_OMNICV:
        return
    
    print("\n\n" + "=" * 80)
    print("寻找正确的投影配置")
    print("=" * 80)
    
    # 创建测试点
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    # 在Down面放置测试点（不同半径）
    test_data = []
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    offsets = [0, 50, 100, 150, 200]
    
    for i, offset in enumerate(offsets):
        px = CUBE_SIZE//2 + offset
        py = CUBE_SIZE//2
        cv2.circle(cube_faces['D'], (px, py), 8, colors[i], -1)
        
        # 计算3D方向
        nx = (px - CUBE_SIZE/2) / (CUBE_SIZE/2)
        direction = np.array([nx, -1, 0])
        direction = direction / np.linalg.norm(direction)
        theta = np.arccos(-direction[1])  # 与-Y的夹角
        
        test_data.append({
            'offset': offset,
            'color': colors[i],
            'theta_rad': theta,
            'theta_deg': np.degrees(theta)
        })
    
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    mapper = fisheyeImgConv()
    
    # 测试angles=(0, -90, 0) - 让相机看向-Y
    fisheye = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, -90, 0)
    )
    
    cx, cy = 512, 512
    
    print("\nangles=(0, -90, 0):")
    print("-" * 80)
    print(f"{'θ(deg)':<10} {'r_equidist':<12} {'r_actual':<12} {'误差':<12}")
    print("-" * 80)
    
    for td in test_data:
        pos = find_color_center(fisheye, td['color'])
        r_theory = FISHEYE_F * td['theta_rad']
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            error = r_actual - r_theory
            print(f"{td['theta_deg']:<10.1f} {r_theory:<12.1f} {r_actual:<12.1f} {error:+.1f}")
    
    # 保存
    output_dir = Path("data/bedlam_dual/fisheye_verification")
    cv2.imwrite(str(output_dir / "test_angles_0_-90_0.png"), fisheye)
    
    # 测试翻转情况下的(0, 0, 225)
    print("\n\nangles=(0, 0, 225) + flip:")
    fisheye_225 = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, 0, 225)
    )
    fisheye_225_flipped = cv2.flip(fisheye_225, 1)
    
    print("-" * 80)
    for td in test_data:
        pos = find_color_center(fisheye_225_flipped, td['color'])
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            print(f"{td['theta_deg']:<10.1f} 实际r={r_actual:.1f}")
        else:
            print(f"{td['theta_deg']:<10.1f} Not visible")


if __name__ == "__main__":
    analyze_omnicv_coordinate_system()
    reverse_engineer_projection()
    test_correct_projection()
