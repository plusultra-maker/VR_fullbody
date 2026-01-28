#!/usr/bin/env python3
"""
高精度Fisheye投影验证脚本

目的：精确验证我们的投影计算与omnicv生成的fisheye图像是否完全对应

方法：
1. 生成精确已知3D位置的彩色标记点（在cubemap的各个方向）
2. 使用与生产完全相同的流程转换为fisheye图像
3. 使用我们的投影函数计算这些点的2D位置
4. 像素级别精确对比（通过颜色匹配找到实际位置）
5. 分析误差模式（是否与径向距离相关）
"""

import numpy as np
import cv2
import os
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    import py360convert
    from omnicv import fisheyeImgConv
    HAS_OMNICV = True
except ImportError as e:
    print(f"Warning: {e}")
    HAS_OMNICV = False

# ============================================================================
# 配置参数（与生产环境完全一致）
# ============================================================================
EQUI_HEIGHT = 1024
EQUI_WIDTH = 2048
FISHEYE_OUT_SHAPE = (1024, 1024)
FISHEYE_F = 326
FISHEYE_W = 1.0
FISHEYE_ANGLES = (0, 0, 225)  # roll, pitch, yaw
CUBE_SIZE = 512  # 每个cubemap面的尺寸

# ============================================================================
# 生成测试cubemap（带精确已知位置的彩色标记）
# ============================================================================
def create_test_cubemap_with_markers():
    """
    创建测试cubemap，在已知3D方向放置彩色标记
    
    Returns:
        cube_faces: dict of face images
        markers_3d: list of (direction_3d, color, name) 
                   direction_3d是单位向量，表示从相机原点到标记的方向
    """
    # 初始化6个面（白色背景）
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    markers_3d = []
    marker_size = 5  # 像素大小
    
    # 在每个面的不同位置放置标记
    # Cubemap坐标约定（右手系）：
    # F (front): 看向-Z, 图像X=+X, 图像Y=-Y
    # B (back):  看向+Z, 图像X=-X, 图像Y=-Y
    # L (left):  看向-X, 图像X=-Z, 图像Y=-Y
    # R (right): 看向+X, 图像X=+Z, 图像Y=-Y
    # U (up):    看向+Y, 图像X=+X, 图像Y=-Z
    # D (down):  看向-Y, 图像X=+X, 图像Y=+Z
    
    def pixel_to_direction(face, px, py):
        """将cubemap像素位置转换为3D方向向量"""
        # 归一化到[-1, 1]
        nx = (px - CUBE_SIZE/2) / (CUBE_SIZE/2)
        ny = (py - CUBE_SIZE/2) / (CUBE_SIZE/2)
        
        if face == 'F':
            d = np.array([nx, -ny, -1])
        elif face == 'B':
            d = np.array([-nx, -ny, 1])
        elif face == 'L':
            d = np.array([-1, -ny, -nx])
        elif face == 'R':
            d = np.array([1, -ny, nx])
        elif face == 'U':
            d = np.array([nx, 1, -ny])
        elif face == 'D':
            d = np.array([nx, -1, ny])
        
        return d / np.linalg.norm(d)
    
    def add_marker(face, px, py, color, name):
        """在指定位置添加彩色标记"""
        px, py = int(px), int(py)
        cv2.circle(cube_faces[face], (px, py), marker_size, color, -1)
        direction = pixel_to_direction(face, px, py)
        markers_3d.append((direction, color, name))
    
    # 颜色定义（BGR格式，确保每个颜色唯一可识别）
    colors = [
        (0, 0, 255),      # 红
        (0, 255, 0),      # 绿
        (255, 0, 0),      # 蓝
        (0, 255, 255),    # 黄
        (255, 0, 255),    # 品红
        (255, 255, 0),    # 青
        (0, 128, 255),    # 橙
        (128, 0, 255),    # 粉
        (255, 128, 0),    # 天蓝
        (0, 128, 128),    # 橄榄
        (128, 128, 0),    # 深青
        (128, 0, 128),    # 紫
    ]
    
    color_idx = 0
    
    # 在Front面（-Z方向）添加多个标记，覆盖不同角度
    # 中心
    add_marker('F', CUBE_SIZE//2, CUBE_SIZE//2, colors[color_idx], "F_center"); color_idx += 1
    
    # 不同偏移量（对应不同入射角）
    offsets = [50, 100, 150, 200]  # 像素偏移
    for i, offset in enumerate(offsets):
        # 水平偏移（右）
        add_marker('F', CUBE_SIZE//2 + offset, CUBE_SIZE//2, colors[color_idx % len(colors)], f"F_right_{offset}")
        color_idx += 1
        
        # 水平偏移（左）  
        add_marker('F', CUBE_SIZE//2 - offset, CUBE_SIZE//2, colors[color_idx % len(colors)], f"F_left_{offset}")
        color_idx += 1
        
        # 垂直偏移（下）
        add_marker('F', CUBE_SIZE//2, CUBE_SIZE//2 + offset, colors[color_idx % len(colors)], f"F_down_{offset}")
        color_idx += 1
        
        # 垂直偏移（上）
        add_marker('F', CUBE_SIZE//2, CUBE_SIZE//2 - offset, colors[color_idx % len(colors)], f"F_up_{offset}")
        color_idx += 1
        
        # 对角线（右下）
        add_marker('F', CUBE_SIZE//2 + offset, CUBE_SIZE//2 + offset, colors[color_idx % len(colors)], f"F_diagRD_{offset}")
        color_idx += 1
    
    # 在Down面（-Y方向，即我们fisheye相机看向的方向）添加标记
    # 这些点应该出现在fisheye图像中心附近
    add_marker('D', CUBE_SIZE//2, CUBE_SIZE//2, colors[color_idx % len(colors)], "D_center")
    color_idx += 1
    
    for offset in [50, 100, 150, 200]:
        add_marker('D', CUBE_SIZE//2 + offset, CUBE_SIZE//2, colors[color_idx % len(colors)], f"D_right_{offset}")
        color_idx += 1
        add_marker('D', CUBE_SIZE//2, CUBE_SIZE//2 + offset, colors[color_idx % len(colors)], f"D_forward_{offset}")
        color_idx += 1
    
    return cube_faces, markers_3d


def find_marker_center_subpixel(image, target_color, search_radius=30):
    """
    在图像中找到指定颜色标记的亚像素中心位置
    
    使用质心法获得亚像素精度
    """
    # 创建颜色掩码（允许一定容差）
    tolerance = 30
    lower = np.array([max(0, c - tolerance) for c in target_color])
    upper = np.array([min(255, c + tolerance) for c in target_color])
    mask = cv2.inRange(image, lower, upper)
    
    # 找到所有匹配像素
    coords = np.column_stack(np.where(mask > 0))
    
    if len(coords) == 0:
        return None
    
    # 计算质心（亚像素精度）
    center_y = np.mean(coords[:, 0])
    center_x = np.mean(coords[:, 1])
    
    return (center_x, center_y)


def our_projection_function(direction_3d, f=326.0, img_w=1024, img_h=1024):
    """
    我们当前使用的Equidistant fisheye投影
    
    假设相机朝向-Y（SMPLX坐标系中的head向下方向）
    但这里我们需要考虑FISHEYE_ANGLES的影响
    
    direction_3d: 世界坐标系中的单位方向向量
    """
    # FISHEYE_ANGLES = (0, 0, 225) 对应 roll=0, pitch=0, yaw=225度
    # 这意味着相机绕Z轴旋转了225度
    # 需要将方向向量变换到相机坐标系
    
    # 首先应用yaw旋转的逆变换（将世界方向变换到相机方向）
    yaw_rad = np.radians(-225)  # 逆变换
    cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
    R_yaw = np.array([
        [cos_y, -sin_y, 0],
        [sin_y, cos_y, 0],
        [0, 0, 1]
    ])
    
    d = R_yaw @ direction_3d
    
    # 现在d在旋转后的坐标系中
    # 对于equirectangular到fisheye的转换，相机默认看向某个方向
    # omnicv的默认相机坐标系：Z朝前，Y朝下，X朝右
    
    x, y, z = d
    
    # 计算入射角theta（与光轴Z的夹角）
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r_3d, -1.0, 1.0))
    
    # 计算方位角phi
    phi = np.arctan2(y, x)
    
    # Equidistant投影：r = f * theta
    r_2d = f * theta
    
    # 转换为图像坐标
    cx, cy = img_w / 2, img_h / 2
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    return (u, v)


def analyze_projection_error():
    """
    主分析函数：比较omnicv生成的fisheye与我们的投影计算
    """
    if not HAS_OMNICV:
        print("ERROR: omnicv not installed. Please run: pip install omnicv")
        return
    
    print("=" * 80)
    print("高精度Fisheye投影验证")
    print("=" * 80)
    
    # Step 1: 创建测试cubemap
    print("\n[Step 1] 创建测试cubemap...")
    cube_faces, markers_3d = create_test_cubemap_with_markers()
    print(f"  创建了 {len(markers_3d)} 个标记点")
    
    # 保存cubemap用于检查
    output_dir = Path("data/bedlam_dual/fisheye_verification")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for face, img in cube_faces.items():
        cv2.imwrite(str(output_dir / f"cubemap_{face}.png"), img)
    
    # Step 2: 转换为equirectangular
    print("\n[Step 2] 转换为equirectangular...")
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    cv2.imwrite(str(output_dir / "equirectangular.png"), equi_img)
    
    # Step 3: 转换为fisheye（与生产环境完全一致）
    print("\n[Step 3] 转换为fisheye...")
    mapper = fisheyeImgConv()
    fisheye_img = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=FISHEYE_ANGLES
    )
    
    # 水平翻转（与生产环境一致）
    fisheye_img_flipped = cv2.flip(fisheye_img, 1)
    
    cv2.imwrite(str(output_dir / "fisheye_no_flip.png"), fisheye_img)
    cv2.imwrite(str(output_dir / "fisheye_with_flip.png"), fisheye_img_flipped)
    
    # Step 4: 在fisheye图像中找到每个标记的实际位置
    print("\n[Step 4] 定位标记点...")
    print("-" * 100)
    print(f"{'Name':<20} {'Color(BGR)':<15} {'Actual(x,y)':<20} {'Predicted(x,y)':<20} {'Error(px)':<15} {'Theta(deg)':<10}")
    print("-" * 100)
    
    errors = []
    
    for direction, color, name in markers_3d:
        # 在翻转后的图像中找标记
        actual_pos = find_marker_center_subpixel(fisheye_img_flipped, color)
        
        # 使用我们的投影函数计算预期位置
        predicted_pos = our_projection_function(direction, FISHEYE_F)
        
        # 由于图像做了水平翻转，预测位置的x也需要翻转
        predicted_pos_flipped = (FISHEYE_OUT_SHAPE[1] - predicted_pos[0], predicted_pos[1])
        
        # 计算入射角（用于分析）
        theta_deg = np.degrees(np.arccos(np.clip(direction[2], -1, 1)))
        
        if actual_pos is not None:
            error = np.sqrt((actual_pos[0] - predicted_pos_flipped[0])**2 + 
                           (actual_pos[1] - predicted_pos_flipped[1])**2)
            errors.append({
                'name': name,
                'theta': theta_deg,
                'error': error,
                'actual': actual_pos,
                'predicted': predicted_pos_flipped,
                'radial_error': np.sqrt((actual_pos[0]-512)**2 + (actual_pos[1]-512)**2) - 
                               np.sqrt((predicted_pos_flipped[0]-512)**2 + (predicted_pos_flipped[1]-512)**2)
            })
            
            print(f"{name:<20} {str(color):<15} ({actual_pos[0]:.2f}, {actual_pos[1]:.2f})    "
                  f"({predicted_pos_flipped[0]:.2f}, {predicted_pos_flipped[1]:.2f})    "
                  f"{error:.2f}px         {theta_deg:.1f}")
        else:
            print(f"{name:<20} {str(color):<15} NOT FOUND              "
                  f"({predicted_pos_flipped[0]:.2f}, {predicted_pos_flipped[1]:.2f})    "
                  f"N/A              {theta_deg:.1f}")
    
    print("-" * 100)
    
    # Step 5: 分析误差模式
    print("\n[Step 5] 误差分析...")
    if errors:
        avg_error = np.mean([e['error'] for e in errors])
        max_error = np.max([e['error'] for e in errors])
        
        # 检查径向误差模式（正值表示实际比预测更靠外）
        radial_errors = [e['radial_error'] for e in errors]
        avg_radial = np.mean(radial_errors)
        
        print(f"\n  平均误差: {avg_error:.3f} 像素")
        print(f"  最大误差: {max_error:.3f} 像素")
        print(f"  平均径向偏差: {avg_radial:.3f} 像素")
        
        if avg_radial > 0:
            print(f"\n  ⚠️ 实际位置比预测更靠外（远离中心）约 {avg_radial:.2f} 像素")
            print(f"     这意味着我们的投影计算的r太小了")
        elif avg_radial < 0:
            print(f"\n  ⚠️ 实际位置比预测更靠内（靠近中心）约 {-avg_radial:.2f} 像素")
            print(f"     这意味着我们的投影计算的r太大了")
        
        # 按角度分组分析
        print("\n  按入射角分析误差:")
        theta_bins = [(0, 30), (30, 60), (60, 90)]
        for low, high in theta_bins:
            bin_errors = [e for e in errors if low <= e['theta'] < high]
            if bin_errors:
                avg = np.mean([e['error'] for e in bin_errors])
                avg_r = np.mean([e['radial_error'] for e in bin_errors])
                print(f"    θ ∈ [{low}°, {high}°): 平均误差 {avg:.3f}px, 径向偏差 {avg_r:+.3f}px")
    
    # Step 6: 创建可视化对比图
    print("\n[Step 6] 生成可视化...")
    vis_img = fisheye_img_flipped.copy()
    
    for e in errors:
        actual = (int(e['actual'][0]), int(e['actual'][1]))
        pred = (int(e['predicted'][0]), int(e['predicted'][1]))
        
        # 绿色圆圈标记实际位置
        cv2.circle(vis_img, actual, 8, (0, 255, 0), 2)
        # 红色十字标记预测位置
        cv2.drawMarker(vis_img, pred, (0, 0, 255), cv2.MARKER_CROSS, 10, 2)
        # 黄色线连接两者
        cv2.line(vis_img, actual, pred, (0, 255, 255), 1)
    
    cv2.imwrite(str(output_dir / "comparison_visualization.png"), vis_img)
    
    print(f"\n✅ 结果已保存到: {output_dir}")
    print(f"   - cubemap_*.png: 原始cubemap各面")
    print(f"   - equirectangular.png: 全景图")
    print(f"   - fisheye_no_flip.png: 未翻转的fisheye")
    print(f"   - fisheye_with_flip.png: 翻转后的fisheye")
    print(f"   - comparison_visualization.png: 误差可视化（绿圈=实际，红叉=预测）")
    
    return errors


def test_alternative_projections():
    """
    测试不同的投影模型，找出最匹配omnicv输出的模型
    """
    if not HAS_OMNICV:
        print("ERROR: omnicv not installed")
        return
    
    print("\n" + "=" * 80)
    print("测试不同投影模型")
    print("=" * 80)
    
    # 创建测试数据
    cube_faces, markers_3d = create_test_cubemap_with_markers()
    
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    mapper = fisheyeImgConv()
    fisheye_img = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=FISHEYE_ANGLES
    )
    fisheye_img_flipped = cv2.flip(fisheye_img, 1)
    
    # 定义不同的投影模型
    def equidistant(theta, f):
        """r = f * theta"""
        return f * theta
    
    def fov_model(theta, f, w=1.0):
        """FOV模型: r = (1/w) * atan(2*tan(w*theta/2)) * (2f)
        当w=1时简化"""
        if abs(w - 1.0) < 1e-6:
            # w=1时的简化形式
            return f * theta  # 实际上等同于equidistant
        else:
            return (2 * f / w) * np.arctan(2 * np.tan(w * theta / 2))
    
    def stereographic(theta, f):
        """r = 2 * f * tan(theta/2)"""
        return 2 * f * np.tan(theta / 2)
    
    def equisolid(theta, f):
        """r = 2 * f * sin(theta/2)"""
        return 2 * f * np.sin(theta / 2)
    
    def orthographic(theta, f):
        """r = f * sin(theta)"""
        return f * np.sin(theta)
    
    # 测试每个模型
    models = {
        'Equidistant (r=f*θ)': lambda t, f: equidistant(t, f),
        'Stereographic (r=2f*tan(θ/2))': lambda t, f: stereographic(t, f),
        'Equisolid (r=2f*sin(θ/2))': lambda t, f: equisolid(t, f),
        'Orthographic (r=f*sin(θ))': lambda t, f: orthographic(t, f),
    }
    
    # 同时测试不同的f值
    f_values = [300, 310, 320, 326, 330, 340, 350]
    
    print("\n测试不同模型和焦距组合...")
    print("-" * 80)
    
    best_result = None
    best_error = float('inf')
    
    for model_name, proj_func in models.items():
        for f_test in f_values:
            errors = []
            
            for direction, color, name in markers_3d:
                actual_pos = find_marker_center_subpixel(fisheye_img_flipped, color)
                if actual_pos is None:
                    continue
                
                # 应用yaw变换
                yaw_rad = np.radians(-225)
                cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
                R_yaw = np.array([
                    [cos_y, -sin_y, 0],
                    [sin_y, cos_y, 0],
                    [0, 0, 1]
                ])
                d = R_yaw @ direction
                
                x, y, z = d
                theta = np.arccos(np.clip(z / np.linalg.norm(d), -1.0, 1.0))
                phi = np.arctan2(y, x)
                
                r_2d = proj_func(theta, f_test)
                
                cx, cy = 512, 512
                pred_x = cx + r_2d * np.cos(phi)
                pred_y = cy + r_2d * np.sin(phi)
                
                # 翻转x
                pred_x = 1024 - pred_x
                
                error = np.sqrt((actual_pos[0] - pred_x)**2 + (actual_pos[1] - pred_y)**2)
                errors.append(error)
            
            if errors:
                avg_error = np.mean(errors)
                if avg_error < best_error:
                    best_error = avg_error
                    best_result = (model_name, f_test, avg_error)
                
                if avg_error < 5:  # 只显示误差小于5像素的
                    print(f"  {model_name:<35} f={f_test}: 平均误差 {avg_error:.3f} px")
    
    print("-" * 80)
    if best_result:
        print(f"\n🏆 最佳匹配: {best_result[0]}, f={best_result[1]}, 误差={best_result[2]:.3f} px")


if __name__ == "__main__":
    errors = analyze_projection_error()
    print("\n")
    test_alternative_projections()
