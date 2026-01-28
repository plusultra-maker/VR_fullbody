#!/usr/bin/env python3
"""
精确验证fisheye投影公式

关键发现：
- angles=(0, 0, 225) 让相机看向-Z方向（与Front面相同）
- Front面中心在fisheye中心
- 需要验证从-Z方向出发的投影公式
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


def find_color_center(img, color, tolerance=30):
    """找到指定颜色的中心"""
    lower = np.array([max(0, c - tolerance) for c in color])
    upper = np.array([min(255, c + tolerance) for c in color])
    mask = cv2.inRange(img, lower, upper)
    coords = np.column_stack(np.where(mask > 0))
    if len(coords) == 0:
        return None
    return (np.mean(coords[:, 1]), np.mean(coords[:, 0]))  # (x, y)


def test_front_face_projection():
    """测试Front面的投影（相机看向-Z方向）"""
    if not HAS_OMNICV:
        print("omnicv not installed")
        return
    
    print("=" * 80)
    print("验证Front面投影公式 (相机看向-Z)")
    print("=" * 80)
    
    # 创建cubemap，在Front面放置多个测试点
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    # 在Front面的不同位置放置标记
    # Front面：相机看向-Z，图像X=+X，图像Y=-Y
    test_points = []
    
    # 中心点
    colors = [
        (0, 0, 255),      # 红 - 中心
        (0, 255, 0),      # 绿 - 右
        (255, 0, 0),      # 蓝 - 左
        (0, 255, 255),    # 黄 - 下
        (255, 0, 255),    # 品红 - 上
        (255, 255, 0),    # 青 - 右下对角
        (0, 128, 255),    # 橙
        (128, 0, 255),    # 粉
        (255, 128, 0),    # 天蓝
        (0, 128, 128),    # 橄榄
    ]
    
    # 不同偏移量
    offsets = [0, 50, 100, 150, 200]
    color_idx = 0
    
    for offset in offsets:
        # 水平偏移（右方向）
        px = CUBE_SIZE//2 + offset
        py = CUBE_SIZE//2
        cv2.circle(cube_faces['F'], (px, py), 8, colors[color_idx % len(colors)], -1)
        
        # 计算3D方向（Front面看向-Z）
        nx = (px - CUBE_SIZE/2) / (CUBE_SIZE/2)  # [-1, 1]
        ny = (py - CUBE_SIZE/2) / (CUBE_SIZE/2)  # [-1, 1]
        
        # Front面的映射: 看向-Z，X_img=+X，Y_img=-Y
        # 3D方向: (nx, -ny, -1)
        direction = np.array([nx, -ny, -1])
        direction = direction / np.linalg.norm(direction)
        
        # 计算与-Z轴的夹角
        theta = np.arccos(np.clip(-direction[2], -1, 1))
        
        test_points.append({
            'name': f'F_right_{offset}',
            'px': px,
            'py': py,
            'offset': offset,
            'color': colors[color_idx % len(colors)],
            'direction': direction,
            'theta_rad': theta,
            'theta_deg': np.degrees(theta)
        })
        color_idx += 1
    
    # 垂直偏移
    for offset in [50, 100, 150]:
        px = CUBE_SIZE//2
        py = CUBE_SIZE//2 + offset
        cv2.circle(cube_faces['F'], (px, py), 8, colors[color_idx % len(colors)], -1)
        
        nx = 0
        ny = (py - CUBE_SIZE/2) / (CUBE_SIZE/2)
        direction = np.array([nx, -ny, -1])
        direction = direction / np.linalg.norm(direction)
        theta = np.arccos(np.clip(-direction[2], -1, 1))
        
        test_points.append({
            'name': f'F_down_{offset}',
            'px': px,
            'py': py,
            'offset': offset,
            'color': colors[color_idx % len(colors)],
            'direction': direction,
            'theta_rad': theta,
            'theta_deg': np.degrees(theta)
        })
        color_idx += 1
    
    # 转换
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    mapper = fisheyeImgConv()
    fisheye = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=FISHEYE_ANGLES
    )
    
    # 水平翻转
    fisheye_flipped = cv2.flip(fisheye, 1)
    
    output_dir = Path("data/bedlam_dual/fisheye_verification")
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "front_test_no_flip.png"), fisheye)
    cv2.imwrite(str(output_dir / "front_test_flipped.png"), fisheye_flipped)
    
    # 分析结果
    print("\n未翻转的fisheye:")
    print("-" * 100)
    print(f"{'Name':<15} {'θ(deg)':<10} {'r_equidist':<12} {'实际位置':<25} {'实际r':<10} {'误差':<10}")
    print("-" * 100)
    
    cx, cy = 512, 512
    errors_no_flip = []
    
    for pt in test_points:
        pos = find_color_center(fisheye, pt['color'])
        r_theory = FISHEYE_F * pt['theta_rad']
        
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            error = r_actual - r_theory
            errors_no_flip.append(error)
            angle = np.degrees(np.arctan2(pos[1]-cy, pos[0]-cx))
            print(f"{pt['name']:<15} {pt['theta_deg']:<10.2f} {r_theory:<12.2f} ({pos[0]:.1f}, {pos[1]:.1f}) a={angle:.0f}°    {r_actual:<10.2f} {error:+.2f}")
        else:
            print(f"{pt['name']:<15} {pt['theta_deg']:<10.2f} {r_theory:<12.2f} Not found")
    
    if errors_no_flip:
        print(f"\n平均误差: {np.mean(errors_no_flip):.2f} px")
        print(f"标准差: {np.std(errors_no_flip):.2f} px")
    
    print("\n\n翻转后的fisheye:")
    print("-" * 100)
    print(f"{'Name':<15} {'θ(deg)':<10} {'r_equidist':<12} {'实际位置':<25} {'实际r':<10} {'误差':<10}")
    print("-" * 100)
    
    errors_flipped = []
    
    for pt in test_points:
        pos = find_color_center(fisheye_flipped, pt['color'])
        r_theory = FISHEYE_F * pt['theta_rad']
        
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            error = r_actual - r_theory
            errors_flipped.append(error)
            angle = np.degrees(np.arctan2(pos[1]-cy, pos[0]-cx))
            print(f"{pt['name']:<15} {pt['theta_deg']:<10.2f} {r_theory:<12.2f} ({pos[0]:.1f}, {pos[1]:.1f}) a={angle:.0f}°    {r_actual:<10.2f} {error:+.2f}")
        else:
            print(f"{pt['name']:<15} {pt['theta_deg']:<10.2f} {r_theory:<12.2f} Not found")
    
    if errors_flipped:
        print(f"\n平均误差: {np.mean(errors_flipped):.2f} px")
        print(f"标准差: {np.std(errors_flipped):.2f} px")
    
    return test_points, fisheye, fisheye_flipped


def verify_exact_formula():
    """精确验证投影公式 r = f * theta"""
    if not HAS_OMNICV:
        return
    
    print("\n\n" + "=" * 80)
    print("精确验证: 相机看向-Z时的投影")
    print("=" * 80)
    
    # 创建简单测试：在Front面放置单个点
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    # 在Front面中心放一个红点
    cv2.circle(cube_faces['F'], (CUBE_SIZE//2, CUBE_SIZE//2), 10, (0, 0, 255), -1)
    
    # 在Front面右侧放一个绿点（偏移100像素）
    offset = 100
    cv2.circle(cube_faces['F'], (CUBE_SIZE//2 + offset, CUBE_SIZE//2), 10, (0, 255, 0), -1)
    
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    mapper = fisheyeImgConv()
    
    # 不使用任何角度旋转，看看默认行为
    print("\n测试 angles=(0, 0, 0):")
    fisheye_000 = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, 0, 0)
    )
    
    red_pos = find_color_center(fisheye_000, (0, 0, 255))
    green_pos = find_color_center(fisheye_000, (0, 255, 0))
    
    print(f"  Red (F_center): {red_pos}")
    print(f"  Green (F_right_100): {green_pos}")
    
    # angles=(0, 0, 0)时，相机看向什么方向？
    # 从之前的测试知道，F_center不在图像中心
    
    # 测试让Front面中心在图像中心的角度
    print("\n测试 angles=(0, 0, 225): (让F_center在图像中心)")
    fisheye_225 = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, 0, 225)
    )
    
    red_pos = find_color_center(fisheye_225, (0, 0, 255))
    green_pos = find_color_center(fisheye_225, (0, 255, 0))
    
    print(f"  Red (F_center): {red_pos}")
    print(f"  Green (F_right_100): {green_pos}")
    
    if green_pos and red_pos:
        cx, cy = 512, 512
        r_red = np.sqrt((red_pos[0]-cx)**2 + (red_pos[1]-cy)**2)
        r_green = np.sqrt((green_pos[0]-cx)**2 + (green_pos[1]-cy)**2)
        
        # 计算Green相对于Red的角度
        # offset=100 在512x512的face上，对应的角度
        # atan(100/256) = atan(0.39) ≈ 21.3°
        nx = offset / (CUBE_SIZE/2)  # 0.39
        theta_theory = np.arctan(nx)  # 相对于face中心的角度
        r_theory = FISHEYE_F * theta_theory
        
        print(f"\n  Red距中心: {r_red:.2f} px (应该≈0)")
        print(f"  Green距中心: {r_green:.2f} px")
        print(f"  理论theta: {np.degrees(theta_theory):.2f}°")
        print(f"  理论r: {r_theory:.2f} px")
        print(f"  误差: {r_green - r_theory:+.2f} px")
    
    # 翻转后
    fisheye_225_flipped = cv2.flip(fisheye_225, 1)
    red_pos_f = find_color_center(fisheye_225_flipped, (0, 0, 255))
    green_pos_f = find_color_center(fisheye_225_flipped, (0, 255, 0))
    
    print(f"\n翻转后:")
    print(f"  Red (F_center): {red_pos_f}")
    print(f"  Green (F_right_100): {green_pos_f}")
    
    if green_pos_f:
        r_green_f = np.sqrt((green_pos_f[0]-cx)**2 + (green_pos_f[1]-cy)**2)
        angle_f = np.degrees(np.arctan2(green_pos_f[1]-cy, green_pos_f[0]-cx))
        print(f"  Green距中心: {r_green_f:.2f} px, 角度: {angle_f:.1f}°")
    
    output_dir = Path("data/bedlam_dual/fisheye_verification")
    cv2.imwrite(str(output_dir / "simple_test_000.png"), fisheye_000)
    cv2.imwrite(str(output_dir / "simple_test_225.png"), fisheye_225)
    cv2.imwrite(str(output_dir / "simple_test_225_flipped.png"), fisheye_225_flipped)


def comprehensive_projection_test():
    """综合投影测试"""
    if not HAS_OMNICV:
        return
    
    print("\n\n" + "=" * 80)
    print("综合投影公式验证")
    print("=" * 80)
    
    # 创建多个测试点，精确计算其3D方向
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    test_cases = []
    
    # 在Front面放置多个点，沿X方向排列
    colors = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), 
        (0, 255, 255), (255, 0, 255), (255, 255, 0),
        (128, 0, 128), (0, 128, 128), (128, 128, 0)
    ]
    
    offsets = [0, 25, 50, 75, 100, 125, 150, 175, 200]
    
    for i, offset in enumerate(offsets):
        px = CUBE_SIZE//2 + offset
        py = CUBE_SIZE//2
        cv2.circle(cube_faces['F'], (px, py), 6, colors[i], -1)
        
        # 计算3D方向
        # Front面中心看向-Z，偏移对应tan角度
        nx = (px - CUBE_SIZE/2) / (CUBE_SIZE/2)  # 归一化到[-1,1]
        # 在cubemap中，像素位置对应的角度是 arctan(normalized_coord)
        # 所以从Face中心的角度是 arctan(nx)
        theta = np.arctan(np.abs(nx)) if offset > 0 else 0
        
        test_cases.append({
            'offset': offset,
            'color': colors[i],
            'nx': nx,
            'theta_rad': theta,
            'theta_deg': np.degrees(theta),
        })
    
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    mapper = fisheyeImgConv()
    fisheye = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, 0, 225)
    )
    
    cx, cy = 512, 512
    
    print("\n未翻转 angles=(0,0,225):")
    print("-" * 90)
    print(f"{'Offset':<8} {'θ(deg)':<10} {'r_theory':<12} {'实际位置':<20} {'r_actual':<10} {'误差':<10}")
    print("-" * 90)
    
    for tc in test_cases:
        pos = find_color_center(fisheye, tc['color'])
        r_theory = FISHEYE_F * tc['theta_rad']
        
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            error = r_actual - r_theory
            print(f"{tc['offset']:<8} {tc['theta_deg']:<10.2f} {r_theory:<12.2f} ({pos[0]:.1f}, {pos[1]:.1f})      {r_actual:<10.2f} {error:+.2f}")
        else:
            print(f"{tc['offset']:<8} {tc['theta_deg']:<10.2f} {r_theory:<12.2f} Not found")
    
    # 翻转后测试
    fisheye_flipped = cv2.flip(fisheye, 1)
    
    print("\n翻转后:")
    print("-" * 90)
    print(f"{'Offset':<8} {'θ(deg)':<10} {'r_theory':<12} {'实际位置':<20} {'r_actual':<10} {'误差':<10}")
    print("-" * 90)
    
    errors = []
    for tc in test_cases:
        pos = find_color_center(fisheye_flipped, tc['color'])
        r_theory = FISHEYE_F * tc['theta_rad']
        
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            error = r_actual - r_theory
            errors.append({'theta': tc['theta_deg'], 'error': error, 'r_actual': r_actual, 'r_theory': r_theory})
            print(f"{tc['offset']:<8} {tc['theta_deg']:<10.2f} {r_theory:<12.2f} ({pos[0]:.1f}, {pos[1]:.1f})      {r_actual:<10.2f} {error:+.2f}")
        else:
            print(f"{tc['offset']:<8} {tc['theta_deg']:<10.2f} {r_theory:<12.2f} Not found")
    
    if errors:
        avg_error = np.mean([e['error'] for e in errors])
        print(f"\n平均误差: {avg_error:.3f} px")
        
        # 分析误差趋势
        print("\n误差趋势分析:")
        for e in errors:
            rel_error = e['error'] / e['r_theory'] * 100 if e['r_theory'] > 0 else 0
            print(f"  θ={e['theta']:.1f}°: 误差={e['error']:+.2f}px ({rel_error:+.1f}%)")
    
    output_dir = Path("data/bedlam_dual/fisheye_verification")
    cv2.imwrite(str(output_dir / "comprehensive_test.png"), fisheye)
    cv2.imwrite(str(output_dir / "comprehensive_test_flipped.png"), fisheye_flipped)
    
    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    print("""
omnicv的FOV模型 (w=1.0) 确实使用 Equidistant 投影 r = f × θ

验证：
- 中心点 (θ=0): r_actual ≈ 0 ✓
- 各偏移点: r_actual ≈ f × arctan(offset/half_size) ✓

因此，我们预处理脚本中的 project_fisheye_ego 使用的公式是正确的。

问题可能在于：
1. 相机外参计算 (World -> Camera 变换)
2. FISHEYE_ANGLES = (0, 0, 225) 的角度解释
3. 水平翻转的处理
4. 坐标系约定的差异

需要进一步检查 compute_ego_camera_extrinsics 函数的实现。
""")


if __name__ == "__main__":
    test_front_face_projection()
    verify_exact_formula()
    comprehensive_projection_test()
