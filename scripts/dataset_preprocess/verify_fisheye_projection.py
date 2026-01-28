#!/usr/bin/env python3
"""
Fisheye投影模型验证脚本

目的：验证omnicv的FOV模型与我们预处理脚本中使用的Equidistant模型是否一致

方法：
1. 生成带有已知位置标记点的cubemap图像
2. 使用py360convert转换为equirectangular
3. 使用omnicv的FOV模型转换为fisheye
4. 在fisheye图像上定位标记点的像素位置
5. 使用我们的投影函数计算同样3D点的投影位置
6. 比较两者差异

FOV模型 (omnicv使用):
    r_d = 2 * f * tan(theta / 2)  (当w=1时)
    或更一般地: r_d = (1/w) * arctan(2 * r_u * tan(w * theta_max / 2)) 其中...
    
Equidistant模型 (当前脚本使用):
    r_d = f * theta
"""

import numpy as np
import cv2
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Fisheye参数 (与code_of_cubemap_to_fisheye_image_example.py一致)
FISHEYE_F = 326
FISHEYE_W = 1.0
FISHEYE_OUT_SHAPE = (1024, 1024)
FISHEYE_ANGLES = (0, 0, 225)  # roll, pitch, yaw

# Cubemap配置
CUBE_SIZE = 512  # 每个面的尺寸
EQUI_HEIGHT = 1024
EQUI_WIDTH = 2048


def create_test_cubemap():
    """
    创建带有已知标记点的cubemap图像
    
    标记点策略：
    - 在每个面的特定位置放置不同颜色的圆点
    - 使用网格线帮助可视化
    
    Returns:
        dict: 6个面的图像 {'F': img, 'B': img, ...}
        list: 标记点信息 [(face, pixel_x, pixel_y, color, 3d_direction), ...]
    """
    faces = {}
    markers = []
    
    face_names = ['F', 'B', 'L', 'R', 'U', 'D']
    face_colors = {
        'F': (200, 200, 200),  # 前面 - 浅灰
        'B': (180, 180, 180),  # 后面 - 稍深灰
        'L': (190, 190, 190),  # 左面
        'R': (210, 210, 210),  # 右面
        'U': (220, 220, 220),  # 上面
        'D': (170, 170, 170),  # 下面
    }
    
    # 标记点颜色（BGR格式）
    marker_colors = [
        (0, 0, 255),     # 红
        (0, 255, 0),     # 绿
        (255, 0, 0),     # 蓝
        (0, 255, 255),   # 黄
        (255, 0, 255),   # 紫
        (255, 255, 0),   # 青
    ]
    
    for i, face in enumerate(face_names):
        # 创建底色
        img = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8)
        img[:] = face_colors[face]
        
        # 添加网格线
        grid_step = CUBE_SIZE // 8
        for x in range(0, CUBE_SIZE, grid_step):
            cv2.line(img, (x, 0), (x, CUBE_SIZE), (100, 100, 100), 1)
            cv2.line(img, (0, x), (CUBE_SIZE, x), (100, 100, 100), 1)
        
        # 在中心添加面名称
        cv2.putText(img, face, (CUBE_SIZE//2 - 30, CUBE_SIZE//2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (50, 50, 50), 3)
        
        # 在特定位置添加标记点
        # 中心点
        cx, cy = CUBE_SIZE // 2, CUBE_SIZE // 2
        cv2.circle(img, (cx, cy), 15, marker_colors[i], -1)
        cv2.circle(img, (cx, cy), 15, (0, 0, 0), 2)
        
        # 记录标记点的3D方向
        # Cubemap坐标系：每个面的中心对应特定方向
        direction = get_cubemap_direction(face, cx, cy, CUBE_SIZE)
        markers.append({
            'face': face,
            'pixel': (cx, cy),
            'color': marker_colors[i],
            'direction': direction,
            'name': f'{face}_center'
        })
        
        # 添加偏移点（用于验证非中心位置）
        offsets = [(cx + 100, cy), (cx - 100, cy), (cx, cy + 100), (cx, cy - 100)]
        for j, (ox, oy) in enumerate(offsets):
            if 0 <= ox < CUBE_SIZE and 0 <= oy < CUBE_SIZE:
                color = (marker_colors[i][0]//2, marker_colors[i][1]//2, marker_colors[i][2]//2)
                cv2.circle(img, (ox, oy), 8, color, -1)
                cv2.circle(img, (ox, oy), 8, (0, 0, 0), 1)
                direction = get_cubemap_direction(face, ox, oy, CUBE_SIZE)
                markers.append({
                    'face': face,
                    'pixel': (ox, oy),
                    'color': color,
                    'direction': direction,
                    'name': f'{face}_offset{j}'
                })
        
        faces[face] = img
    
    return faces, markers


def get_cubemap_direction(face, px, py, size):
    """
    根据cubemap面和像素位置计算3D方向向量
    
    Cubemap坐标系约定（OpenGL/标准）：
    - Front (+Z): 看向+Z方向
    - Back (-Z): 看向-Z方向  
    - Left (-X): 看向-X方向
    - Right (+X): 看向+X方向
    - Up (+Y): 看向+Y方向
    - Down (-Y): 看向-Y方向
    
    像素坐标 (0,0) 在左上角
    """
    # 归一化像素坐标到 [-1, 1]
    # 注意：像素坐标(0,0)在左上，(size-1, size-1)在右下
    u = (2.0 * px / (size - 1)) - 1.0  # -1 (左) 到 +1 (右)
    v = (2.0 * py / (size - 1)) - 1.0  # -1 (上) 到 +1 (下)
    
    if face == 'F':  # Front, looking at +Z
        direction = np.array([u, -v, 1.0])
    elif face == 'B':  # Back, looking at -Z
        direction = np.array([-u, -v, -1.0])
    elif face == 'L':  # Left, looking at -X
        direction = np.array([-1.0, -v, -u])
    elif face == 'R':  # Right, looking at +X
        direction = np.array([1.0, -v, u])
    elif face == 'U':  # Up, looking at +Y
        direction = np.array([u, 1.0, v])
    elif face == 'D':  # Down, looking at -Y
        direction = np.array([u, -1.0, -v])
    else:
        raise ValueError(f"Unknown face: {face}")
    
    # 归一化为单位向量
    direction = direction / np.linalg.norm(direction)
    
    return direction


def cubemap_to_equirectangular(faces):
    """
    使用py360convert将cubemap转换为equirectangular
    """
    try:
        import py360convert
    except ImportError:
        print("请安装 py360convert: pip install py360convert")
        sys.exit(1)
    
    equi_img = py360convert.c2e(faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    return equi_img


def equirectangular_to_fisheye(equi_img):
    """
    使用omnicv将equirectangular转换为fisheye（使用FOV模型）
    """
    try:
        from omnicv import fisheyeImgConv
    except ImportError:
        print("请安装 omnicv: pip install omnicv")
        sys.exit(1)
    
    mapper = fisheyeImgConv()
    
    fisheye_img = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=FISHEYE_ANGLES
    )
    
    # 水平翻转（与code_of_cubemap_to_fisheye_image_example.py一致）
    fisheye_img = cv2.flip(fisheye_img, 1)
    
    return fisheye_img


def project_fisheye_equidistant(direction, f=326.0, img_w=1024, img_h=1024):
    """
    当前脚本使用的Equidistant投影模型
    r = f * theta
    """
    x, y, z = direction
    
    # theta: 与光轴的夹角
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r_3d, -1.0, 1.0))
    
    # phi: 在图像平面上的极角
    phi = np.arctan2(y, x)
    
    # Equidistant: r = f * theta
    r_2d = f * theta
    
    # 转换为像素坐标
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 检查有效性
    if z <= 0 or theta > np.pi / 2:
        return None
    
    return (u, v)


def project_fisheye_fov(direction, f=326.0, w=1.0, img_w=1024, img_h=1024):
    """
    FOV模型投影（omnicv使用的模型）
    
    FOV模型的投影公式：
    r_d = (1/w) * arctan(2 * r_u * tan(w/2)) * (2*f)
    
    但对于从3D方向到像素的投影，我们需要：
    r_d = 2 * f * tan(theta * w / 2) / w  (当w != 0)
    或
    r_d = f * theta (当w = 0，退化为equidistant)
    
    实际上omnicv的FOV模型更接近：
    r_d = (2 * f / w) * tan(w * theta / 2)
    """
    x, y, z = direction
    
    # theta: 与光轴的夹角
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r_3d, -1.0, 1.0))
    
    # phi: 在图像平面上的极角
    phi = np.arctan2(y, x)
    
    # FOV model: r = 2 * f * tan(theta / 2) when w = 1
    if abs(w) < 1e-6:
        r_2d = f * theta  # 退化为equidistant
    else:
        # FOV模型
        r_2d = (2.0 * f / w) * np.tan(w * theta / 2.0)
    
    # 转换为像素坐标
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 检查有效性
    if z <= 0 or theta > np.pi / 2:
        return None
    
    return (u, v)


def project_fisheye_stereographic(direction, f=326.0, img_w=1024, img_h=1024):
    """
    Stereographic投影模型
    r = 2 * f * tan(theta / 2)
    """
    x, y, z = direction
    
    # theta: 与光轴的夹角
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r_3d, -1.0, 1.0))
    
    # phi: 在图像平面上的极角
    phi = np.arctan2(y, x)
    
    # Stereographic: r = 2 * f * tan(theta / 2)
    r_2d = 2.0 * f * np.tan(theta / 2.0)
    
    # 转换为像素坐标
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 检查有效性
    if z <= 0 or theta > np.pi / 2:
        return None
    
    return (u, v)


def project_fisheye_equisolid(direction, f=326.0, img_w=1024, img_h=1024):
    """
    Equisolid angle投影模型
    r = 2 * f * sin(theta / 2)
    """
    x, y, z = direction
    
    # theta: 与光轴的夹角
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r_3d, -1.0, 1.0))
    
    # phi: 在图像平面上的极角
    phi = np.arctan2(y, x)
    
    # Equisolid: r = 2 * f * sin(theta / 2)
    r_2d = 2.0 * f * np.sin(theta / 2.0)
    
    # 转换为像素坐标
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 检查有效性
    if z <= 0 or theta > np.pi / 2:
        return None
    
    return (u, v)


def apply_fisheye_angles_rotation(direction, angles):
    """
    应用fisheye的旋转角度
    angles = (roll, pitch, yaw) in degrees
    
    注意：需要匹配omnicv的旋转约定
    """
    roll, pitch, yaw = np.radians(angles)
    
    # 绕Z轴旋转 (yaw)
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    
    # 绕Y轴旋转 (pitch)
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    
    # 绕X轴旋转 (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    
    # 组合旋转（顺序可能需要调整以匹配omnicv）
    R = Rz @ Ry @ Rx
    
    return R @ direction


def find_marker_in_fisheye(fisheye_img, color, tolerance=30):
    """
    在fisheye图像中找到特定颜色的标记点位置
    
    Returns:
        (x, y) 像素坐标或None
    """
    # BGR格式
    lower = np.array([max(0, c - tolerance) for c in color])
    upper = np.array([min(255, c + tolerance) for c in color])
    
    mask = cv2.inRange(fisheye_img, lower, upper)
    
    # 找到轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # 找到最大的轮廓
    largest = max(contours, key=cv2.contourArea)
    
    # 计算中心
    M = cv2.moments(largest)
    if M['m00'] == 0:
        return None
    
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    
    return (cx, cy)


def compare_projections():
    """
    主要的比较函数
    """
    print("=" * 80)
    print("Fisheye投影模型验证")
    print("=" * 80)
    
    # 1. 创建测试cubemap
    print("\n[1] 创建测试cubemap图像...")
    faces, markers = create_test_cubemap()
    
    # 保存cubemap
    output_dir = Path("data/bedlam_dual/fisheye_projection_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, img in faces.items():
        cv2.imwrite(str(output_dir / f"cubemap_{name}.png"), img)
    print(f"    保存到: {output_dir}/cubemap_*.png")
    
    # 2. 转换为equirectangular
    print("\n[2] 转换为equirectangular...")
    equi_img = cubemap_to_equirectangular(faces)
    cv2.imwrite(str(output_dir / "equirectangular.png"), equi_img)
    print(f"    保存到: {output_dir}/equirectangular.png")
    
    # 3. 转换为fisheye
    print("\n[3] 使用omnicv FOV模型转换为fisheye...")
    print(f"    参数: F={FISHEYE_F}, W={FISHEYE_W}, angles={FISHEYE_ANGLES}")
    fisheye_img = equirectangular_to_fisheye(equi_img)
    cv2.imwrite(str(output_dir / "fisheye_omnicv.png"), fisheye_img)
    print(f"    保存到: {output_dir}/fisheye_omnicv.png")
    
    # 4. 比较不同投影模型
    print("\n[4] 比较投影模型...")
    print("-" * 80)
    print(f"{'Marker':<20} {'Actual (omnicv)':<20} {'Equidistant':<20} {'FOV(w=1)':<20} {'Stereographic':<20}")
    print("-" * 80)
    
    projection_models = {
        'Equidistant': lambda d: project_fisheye_equidistant(d, FISHEYE_F),
        'FOV(w=1)': lambda d: project_fisheye_fov(d, FISHEYE_F, FISHEYE_W),
        'Stereographic': lambda d: project_fisheye_stereographic(d, FISHEYE_F),
        'Equisolid': lambda d: project_fisheye_equisolid(d, FISHEYE_F),
    }
    
    results = []
    
    # 只测试Down面的中心点（因为我们的fisheye朝向是向下的）
    # FISHEYE_ANGLES = (0, 0, 225) 对应yaw=225度
    
    for marker in markers:
        if marker['face'] != 'D':  # 只关注Down面（fisheye看向的方向）
            continue
            
        # 在fisheye图像中找到标记点
        actual_pos = find_marker_in_fisheye(fisheye_img, marker['color'], tolerance=50)
        
        direction = marker['direction']
        
        # 应用fisheye角度旋转
        # 注意：这里的旋转需要与omnicv的约定匹配
        rotated_dir = apply_fisheye_angles_rotation(direction, FISHEYE_ANGLES)
        
        # 水平翻转对应X轴取反
        rotated_dir[0] = -rotated_dir[0]
        
        predictions = {}
        for model_name, proj_func in projection_models.items():
            pred = proj_func(rotated_dir)
            predictions[model_name] = pred
        
        actual_str = f"({actual_pos[0]}, {actual_pos[1]})" if actual_pos else "Not found"
        equi_str = f"({predictions['Equidistant'][0]:.1f}, {predictions['Equidistant'][1]:.1f})" if predictions['Equidistant'] else "Invalid"
        fov_str = f"({predictions['FOV(w=1)'][0]:.1f}, {predictions['FOV(w=1)'][1]:.1f})" if predictions['FOV(w=1)'] else "Invalid"
        stereo_str = f"({predictions['Stereographic'][0]:.1f}, {predictions['Stereographic'][1]:.1f})" if predictions['Stereographic'] else "Invalid"
        
        print(f"{marker['name']:<20} {actual_str:<20} {equi_str:<20} {fov_str:<20} {stereo_str:<20}")
        
        results.append({
            'marker': marker,
            'actual': actual_pos,
            'predictions': predictions
        })
    
    # 5. 生成带有比较标记的可视化图像
    print("\n[5] 生成可视化比较图像...")
    vis_img = fisheye_img.copy()
    
    for result in results:
        actual = result['actual']
        if actual:
            # 实际位置 - 绿色圆圈
            cv2.circle(vis_img, actual, 20, (0, 255, 0), 3)
            cv2.putText(vis_img, "Actual", (actual[0]+25, actual[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        for model_name, pred in result['predictions'].items():
            if pred:
                px, py = int(pred[0]), int(pred[1])
                if 0 <= px < 1024 and 0 <= py < 1024:
                    if model_name == 'Equidistant':
                        color = (0, 0, 255)  # 红色
                    elif model_name == 'FOV(w=1)':
                        color = (255, 0, 255)  # 紫色
                    elif model_name == 'Stereographic':
                        color = (255, 255, 0)  # 青色
                    else:
                        color = (128, 128, 0)
                    
                    cv2.circle(vis_img, (px, py), 15, color, 2)
    
    cv2.imwrite(str(output_dir / "comparison_visualization.png"), vis_img)
    print(f"    保存到: {output_dir}/comparison_visualization.png")
    
    print("\n" + "=" * 80)
    print("验证完成！请查看输出目录中的图像进行对比。")
    print("=" * 80)
    
    return results


def test_theta_vs_r_relationship():
    """
    测试不同入射角度(theta)下各模型的r值差异
    这有助于理解为什么离中心越远偏差越大
    """
    print("\n" + "=" * 80)
    print("theta-r 关系对比（入射角度 vs 像素半径）")
    print("=" * 80)
    
    f = 326.0
    w = 1.0
    
    print(f"\n参数: f={f}, w={w}")
    print("-" * 80)
    print(f"{'theta (deg)':<15} {'Equidistant':<15} {'FOV(w=1)':<15} {'Stereographic':<15} {'Diff(Equi-FOV)':<15}")
    print("-" * 80)
    
    thetas_deg = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    
    for theta_deg in thetas_deg:
        theta = np.radians(theta_deg)
        
        r_equidistant = f * theta
        r_fov = (2.0 * f / w) * np.tan(w * theta / 2.0) if w != 0 else r_equidistant
        r_stereographic = 2.0 * f * np.tan(theta / 2.0)
        
        diff = r_equidistant - r_fov
        
        print(f"{theta_deg:<15} {r_equidistant:<15.2f} {r_fov:<15.2f} {r_stereographic:<15.2f} {diff:<15.2f}")
    
    # 绘制曲线
    thetas = np.linspace(0, np.pi/2, 100)
    
    r_equi = f * thetas
    r_fov = (2.0 * f / w) * np.tan(w * thetas / 2.0)
    r_stereo = 2.0 * f * np.tan(thetas / 2.0)
    r_equisolid = 2.0 * f * np.sin(thetas / 2.0)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(np.degrees(thetas), r_equi, 'r-', label='Equidistant: r = f*θ', linewidth=2)
    plt.plot(np.degrees(thetas), r_fov, 'b--', label='FOV(w=1): r = 2f*tan(θ/2)', linewidth=2)
    plt.plot(np.degrees(thetas), r_stereo, 'g-.', label='Stereographic', linewidth=2)
    plt.plot(np.degrees(thetas), r_equisolid, 'm:', label='Equisolid: r = 2f*sin(θ/2)', linewidth=2)
    plt.xlabel('θ (degrees)')
    plt.ylabel('r (pixels)')
    plt.title('Fisheye投影模型对比')
    plt.legend()
    plt.grid(True)
    plt.axhline(y=512, color='k', linestyle=':', alpha=0.5, label='Image boundary')
    
    plt.subplot(1, 2, 2)
    plt.plot(np.degrees(thetas), r_equi - r_fov, 'r-', label='Equidistant - FOV(w=1)', linewidth=2)
    plt.plot(np.degrees(thetas), r_equi - r_stereo, 'g--', label='Equidistant - Stereographic', linewidth=2)
    plt.xlabel('θ (degrees)')
    plt.ylabel('r difference (pixels)')
    plt.title('Equidistant与其他模型的差异')
    plt.legend()
    plt.grid(True)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.5)
    
    plt.tight_layout()
    
    output_dir = Path("data/bedlam_dual/fisheye_projection_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_dir / "theta_r_comparison.png"), dpi=150)
    print(f"\n曲线图保存到: {output_dir}/theta_r_comparison.png")
    
    plt.close()


def verify_with_simple_test():
    """
    简化测试：直接测试不同角度的点
    不依赖于复杂的cubemap转换
    """
    print("\n" + "=" * 80)
    print("简化验证：直接计算几个已知角度的投影位置")
    print("=" * 80)
    
    # 创建一个简单的测试：在fisheye图像上画同心圆
    # 每个圆对应一个theta角度
    
    output_dir = Path("data/bedlam_dual/fisheye_projection_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建一个空白图像
    img = np.ones((1024, 1024, 3), dtype=np.uint8) * 200
    
    f = 326.0
    w = 1.0
    cx, cy = 512, 512
    
    # 绘制同心圆，标注theta值
    for theta_deg in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
        theta = np.radians(theta_deg)
        
        # 使用不同模型计算r
        r_equi = f * theta
        r_fov = (2.0 * f / w) * np.tan(w * theta / 2.0)
        r_stereo = 2.0 * f * np.tan(theta / 2.0)
        
        # Equidistant - 红色
        if r_equi < 512:
            cv2.circle(img, (cx, cy), int(r_equi), (0, 0, 255), 2)
        
        # FOV - 蓝色虚线（近似）
        if r_fov < 512:
            for angle in range(0, 360, 10):
                x = int(cx + r_fov * np.cos(np.radians(angle)))
                y = int(cy + r_fov * np.sin(np.radians(angle)))
                cv2.circle(img, (x, y), 2, (255, 0, 0), -1)
        
        # 标注角度
        if r_equi < 480:
            cv2.putText(img, f"{theta_deg}°", (int(cx + r_equi - 15), cy + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # 添加图例
    cv2.putText(img, "Red: Equidistant", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "Blue dots: FOV(w=1)", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    cv2.imwrite(str(output_dir / "concentric_circles_comparison.png"), img)
    print(f"同心圆对比图保存到: {output_dir}/concentric_circles_comparison.png")
    
    # 关键发现
    print("\n关键发现:")
    print("-" * 60)
    theta_45 = np.radians(45)
    r_equi_45 = f * theta_45
    r_fov_45 = (2.0 * f / w) * np.tan(w * theta_45 / 2.0)
    print(f"在θ=45°时:")
    print(f"  Equidistant: r = {r_equi_45:.2f} pixels")
    print(f"  FOV(w=1):    r = {r_fov_45:.2f} pixels")
    print(f"  差异: {r_equi_45 - r_fov_45:.2f} pixels (Equidistant更大)")
    
    theta_60 = np.radians(60)
    r_equi_60 = f * theta_60
    r_fov_60 = (2.0 * f / w) * np.tan(w * theta_60 / 2.0)
    print(f"\n在θ=60°时:")
    print(f"  Equidistant: r = {r_equi_60:.2f} pixels")
    print(f"  FOV(w=1):    r = {r_fov_60:.2f} pixels")
    print(f"  差异: {r_equi_60 - r_fov_60:.2f} pixels")
    
    print("\n⚠️  结论预览:")
    print("  如果omnicv使用FOV模型，而我们使用Equidistant模型：")
    print("  - 我们计算的r会比实际更大")
    print("  - 即计算的点会比实际更靠外（离中心更远）")
    print("  - 但用户观察到的是向中心偏移...")
    print("  - 这说明可能是FOV模型的r比Equidistant更大（角度较大时）")


if __name__ == "__main__":
    # 先进行理论分析
    test_theta_vs_r_relationship()
    verify_with_simple_test()
    
    # 然后进行实际验证
    print("\n\n")
    try:
        compare_projections()
    except Exception as e:
        print(f"完整验证出错: {e}")
        import traceback
        traceback.print_exc()
