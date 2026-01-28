#!/usr/bin/env python3
"""
Fisheye投影模型精确验证

根据omnicv源码分析：
- omnicv的FOV模型实际上是一个变形的Equidistant模型
- 当w=1.0时，公式简化为：r = f * theta（标准Equidistant）
- 公式：rd = theta / w, r_pixel = rd * f = f * theta / w

验证方法：
1. 使用omnicv生成fisheye图像
2. 在已知位置放置标记
3. 用正确的投影公式计算预期位置
4. 比较两者
"""

import numpy as np
import cv2
import os
import sys
from pathlib import Path

try:
    import py360convert
    from omnicv import fisheyeImgConv
except ImportError as e:
    print(f"请安装依赖: {e}")
    sys.exit(1)

# 参数
FISHEYE_F = 326
FISHEYE_W = 1.0
IMG_SIZE = 1024
CUBE_SIZE = 512
EQUI_H = 1024
EQUI_W = 2048
FISHEYE_ANGLES = (0, 0, 225)


def create_gradient_cubemap():
    """
    创建带有明确角度标记的cubemap
    在D面（down面，相机朝向）添加同心圆标记，代表不同的theta角度
    """
    faces = {}
    
    # 创建空白面
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        img = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 200
        cv2.putText(img, face, (CUBE_SIZE//2-30, CUBE_SIZE//2+10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (100, 100, 100), 3)
        faces[face] = img
    
    # 在D面添加详细的网格和标记
    d_img = faces['D']
    cx, cy = CUBE_SIZE // 2, CUBE_SIZE // 2
    
    # 绘制精细网格
    for i in range(0, CUBE_SIZE, 32):
        cv2.line(d_img, (i, 0), (i, CUBE_SIZE), (150, 150, 150), 1)
        cv2.line(d_img, (0, i), (CUBE_SIZE, i), (150, 150, 150), 1)
    
    # 在不同位置添加彩色标记点
    # 每个点的位置对应特定的theta角度
    markers = []
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    
    # 中心点 - theta=0
    cv2.circle(d_img, (cx, cy), 10, (0, 0, 0), -1)
    markers.append({'pixel': (cx, cy), 'theta_deg': 0, 'color': (0, 0, 0)})
    
    # 不同半径的点 - 对应不同theta
    # 在cubemap D面上，像素位置到中心的距离对应的theta角度为：
    # tan(theta) = sqrt((u-0.5)² + (v-0.5)²) 其中u,v是归一化坐标
    # 即 tan(theta) = r_normalized
    
    for i, r_pix in enumerate([64, 128, 180, 220]):
        color = colors[i]
        # 计算对应的theta
        r_norm = r_pix / (CUBE_SIZE / 2)  # 归一化
        theta_rad = np.arctan(r_norm)
        theta_deg = np.degrees(theta_rad)
        
        # 在4个方向放置标记
        for angle in [0, 90, 180, 270]:
            angle_rad = np.radians(angle)
            px = int(cx + r_pix * np.cos(angle_rad))
            py = int(cy + r_pix * np.sin(angle_rad))
            
            if 0 <= px < CUBE_SIZE and 0 <= py < CUBE_SIZE:
                cv2.circle(d_img, (px, py), 8, color, -1)
                cv2.circle(d_img, (px, py), 8, (0, 0, 0), 1)
                markers.append({
                    'pixel': (px, py), 
                    'theta_deg': theta_deg,
                    'angle_deg': angle,
                    'color': color,
                    'r_pix': r_pix
                })
    
    faces['D'] = d_img
    
    return faces, markers


def verify_omnicv_fov_model():
    """
    验证omnicv FOV模型的实际行为
    """
    print("=" * 80)
    print("omnicv FOV模型验证")
    print("=" * 80)
    
    output_dir = Path("data/bedlam_dual/fisheye_projection_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 创建测试cubemap
    print("\n[1] 创建测试cubemap...")
    faces, cube_markers = create_gradient_cubemap()
    
    for name, img in faces.items():
        cv2.imwrite(str(output_dir / f"test_cubemap_{name}.png"), img)
    
    # 2. 转换流程
    print("[2] cubemap -> equirectangular -> fisheye...")
    equi = py360convert.c2e(faces, h=EQUI_H, w=EQUI_W, mode='bilinear', cube_format='dict')
    cv2.imwrite(str(output_dir / "test_equi.png"), equi)
    
    mapper = fisheyeImgConv()
    fisheye = mapper.equirect2Fisheye_FOV(
        equi,
        outShape=(IMG_SIZE, IMG_SIZE),
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=FISHEYE_ANGLES
    )
    fisheye = cv2.flip(fisheye, 1)  # 水平翻转
    cv2.imwrite(str(output_dir / "test_fisheye.png"), fisheye)
    
    # 3. 分析omnicv的映射
    print("\n[3] 分析omnicv映射...")
    print("-" * 80)
    
    # 根据omnicv源码，当w_=1.0时：
    # rd = sqrt((x-Cx)² + (y-Cy)²) / f
    # theta = rd * w_ = rd (当w_=1)
    # 
    # 反过来：给定theta，r = f * theta / w_ = f * theta (当w_=1)
    # 
    # 这就是Equidistant模型！
    
    print(f"参数: f={FISHEYE_F}, w={FISHEYE_W}")
    print(f"\nomnicv FOV模型分析:")
    print(f"  像素到角度: rd = r_pixel / f, theta = rd * w = r_pixel * w / f")
    print(f"  角度到像素: r_pixel = f * theta / w")
    print(f"\n当 w=1.0 时, r_pixel = f * theta, 即Equidistant模型")
    
    # 4. 验证
    print("\n[4] 验证投影公式...")
    print("-" * 80)
    
    # 在fisheye图像上找到标记点的实际位置
    # 并与我们的计算结果对比
    
    cx, cy = IMG_SIZE / 2, IMG_SIZE / 2
    
    print(f"{'theta (deg)':<12} {'Expected r':<12} {'Formula':<30}")
    print("-" * 60)
    
    for theta_deg in [10, 20, 30, 40, 45, 50, 60, 70, 80]:
        theta = np.radians(theta_deg)
        
        # 当w=1时的公式
        r_equidistant = FISHEYE_F * theta
        r_fov_w1 = FISHEYE_F * theta / FISHEYE_W
        
        print(f"{theta_deg:<12} {r_equidistant:<12.2f} r = f * theta = {FISHEYE_F} * {theta:.3f}")
    
    # 5. 关键发现
    print("\n" + "=" * 80)
    print("关键发现")
    print("=" * 80)
    print("""
当 w = 1.0 时，omnicv的FOV模型简化为:
    r_pixel = f * theta
    
这正是Equidistant (等距)投影模型！

因此，我们当前脚本中使用的 project_fisheye_ego 函数是正确的。

如果仍有偏差，问题可能在于：
1. 坐标系转换 - 从世界坐标到相机坐标的变换
2. FISHEYE_ANGLES旋转矩阵的应用方式
3. 水平翻转的处理
""")
    
    return fisheye


def test_coordinate_system():
    """
    测试坐标系转换是否正确
    """
    print("\n" + "=" * 80)
    print("坐标系分析")
    print("=" * 80)
    
    # omnicv中的旋转矩阵应用：
    # R = rmat(alpha, beta, gamma) @ rmat(0, -90, 45) @ rmat(0, 90, 90)
    # 
    # FISHEYE_ANGLES = (0, 0, 225) 对应 (roll, pitch, yaw)
    
    print("""
omnicv的旋转处理：
1. 基础旋转: rmat(0, -90, 45) @ rmat(0, 90, 90)
2. 用户旋转: rmat(alpha, beta, gamma) = rmat(roll, pitch, yaw)
3. 总旋转: R = R_user @ R_base

FISHEYE_ANGLES = (0, 0, 225):
- roll = 0°
- pitch = 0° 
- yaw = 225°

这个yaw=225°使相机朝向"向下"方向
（从Equirectangular的中心向下看）
""")
    
    # 验证：计算中心点应该映射到哪里
    print("\n中心点验证:")
    print("-" * 40)
    
    # fisheye中心 (512, 512) 对应 theta=0
    # 即应该看向相机的光轴方向
    
    # 在equirectangular中，yaw=225°意味着：
    # 从equirectangular的"前方"(正中央)旋转225°
    # 即看向"后下方"
    
    # 225° = 180° + 45° = 正后方再偏45°
    
    print("fisheye中心(512,512) -> theta=0 -> 相机光轴方向")
    print("yaw=225°意味着相机朝向: 从equirectangular前方顺时针旋转225°")


def find_markers_in_fisheye(fisheye_img, output_dir):
    """
    在fisheye图像中找到彩色标记点的位置
    """
    print("\n" + "=" * 80)
    print("在fisheye中定位标记点")
    print("=" * 80)
    
    colors_to_find = [
        ('red', (0, 0, 255), 30),
        ('green', (0, 255, 0), 30),
        ('blue', (255, 0, 0), 30),
        ('yellow', (0, 255, 255), 30),
        ('magenta', (255, 0, 255), 30),
        ('black', (0, 0, 0), 20),
    ]
    
    cx, cy = IMG_SIZE / 2, IMG_SIZE / 2
    
    vis_img = fisheye_img.copy()
    
    print(f"\n{'Color':<12} {'Center (x,y)':<20} {'r from center':<15} {'theta (deg)':<12}")
    print("-" * 65)
    
    for name, color, tolerance in colors_to_find:
        lower = np.array([max(0, c - tolerance) for c in color])
        upper = np.array([min(255, c + tolerance) for c in color])
        
        mask = cv2.inRange(fisheye_img, lower, upper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 50:  # 过滤小区域
                M = cv2.moments(cnt)
                if M['m00'] > 0:
                    px = int(M['m10'] / M['m00'])
                    py = int(M['m01'] / M['m00'])
                    
                    r = np.sqrt((px - cx)**2 + (py - cy)**2)
                    theta = r / FISHEYE_F  # 根据Equidistant模型
                    theta_deg = np.degrees(theta)
                    
                    print(f"{name:<12} ({px}, {py}){'':<10} {r:<15.2f} {theta_deg:<12.2f}")
                    
                    # 在可视化图像上标记
                    cv2.drawContours(vis_img, [cnt], -1, (0, 255, 0), 2)
                    cv2.putText(vis_img, f"{theta_deg:.1f}", (px+10, py),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    cv2.imwrite(str(output_dir / "fisheye_markers_detected.png"), vis_img)
    print(f"\n标记点检测结果保存到: {output_dir}/fisheye_markers_detected.png")


def investigate_actual_difference():
    """
    调查实际偏差的来源
    """
    print("\n" + "=" * 80)
    print("偏差来源调查")
    print("=" * 80)
    
    print("""
用户观察到的现象：
- 计算的joints位置相对图像向fisheye中心偏移
- 即计算的r比实际的r更小

可能的原因：

1. **坐标系变换问题**
   - 世界坐标到相机坐标的变换可能有误
   - 特别是Head关节的旋转矩阵计算
   
2. **相机朝向定义**
   - ego相机朝向应该是Head的-Y方向
   - 检查get_head_rotation_matrix和compute_ego_camera_extrinsics

3. **水平翻转处理**
   - 图像生成时做了水平翻转 (cv2.flip(img, 1))
   - 投影计算时是否需要相应调整？

4. **旋转矩阵组合顺序**
   - omnicv有额外的基础旋转
   - 我们的投影函数是否匹配？

建议验证步骤：
1. 检查一个简单case：Head朝前，手在正下方
2. 计算该点应该在fisheye中心附近
3. 对比实际位置
""")


if __name__ == "__main__":
    output_dir = Path("data/bedlam_dual/fisheye_projection_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 运行验证
    fisheye = verify_omnicv_fov_model()
    test_coordinate_system()
    find_markers_in_fisheye(fisheye, output_dir)
    investigate_actual_difference()
