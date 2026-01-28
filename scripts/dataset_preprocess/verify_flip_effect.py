#!/usr/bin/env python3
"""
直接验证：水平翻转对fisheye投影的影响

问题分析：
- fisheye图像生成时做了 cv2.flip(img, 1) - 水平翻转
- 这意味着 x_final = img_w - 1 - x_original
- 我们的投影计算需要考虑这个翻转

如果没有处理翻转，计算的x会与实际x存在镜像关系
这可能导致看起来"向中心偏移"的效果（取决于具体位置）
"""

import numpy as np
import cv2
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

FISHEYE_F = 326
FISHEYE_W = 1.0
IMG_SIZE = 1024


def project_fisheye_original(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """
    原始的Equidistant投影（不考虑翻转）
    """
    x_opt = joints_cam[:, 0]
    y_opt = joints_cam[:, 1]
    z_opt = joints_cam[:, 2]
    
    r_3d = np.sqrt(x_opt**2 + y_opt**2 + z_opt**2)
    safe_r = np.maximum(r_3d, 1e-6)
    theta = np.arccos(np.clip(z_opt / safe_r, -1.0, 1.0))
    phi = np.arctan2(y_opt, x_opt)
    
    r_2d = f * theta
    
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    is_valid = (z_opt > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels


def project_fisheye_with_flip(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """
    考虑水平翻转的Equidistant投影
    
    图像生成时做了 cv2.flip(img, 1)
    这意味着 x_displayed = img_w - 1 - x_computed
    
    等价于在投影计算时对x取反
    """
    x_opt = joints_cam[:, 0]
    y_opt = joints_cam[:, 1]
    z_opt = joints_cam[:, 2]
    
    r_3d = np.sqrt(x_opt**2 + y_opt**2 + z_opt**2)
    safe_r = np.maximum(r_3d, 1e-6)
    theta = np.arccos(np.clip(z_opt / safe_r, -1.0, 1.0))
    phi = np.arctan2(y_opt, x_opt)
    
    r_2d = f * theta
    
    cx, cy = img_w / 2.0, img_h / 2.0
    
    # 原始计算
    u_orig = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 应用水平翻转: x_final = img_w - 1 - x_orig ≈ img_w - x_orig (对于大图像)
    u = img_w - u_orig
    
    is_valid = (z_opt > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels


def project_fisheye_negate_x(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """
    在phi计算时对x取反（等价于在相机坐标系中翻转）
    """
    x_opt = joints_cam[:, 0]
    y_opt = joints_cam[:, 1]
    z_opt = joints_cam[:, 2]
    
    r_3d = np.sqrt(x_opt**2 + y_opt**2 + z_opt**2)
    safe_r = np.maximum(r_3d, 1e-6)
    theta = np.arccos(np.clip(z_opt / safe_r, -1.0, 1.0))
    
    # 对x取反来处理翻转
    phi = np.arctan2(y_opt, -x_opt)  # 注意这里的负号
    
    r_2d = f * theta
    
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    is_valid = (z_opt > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels


def analyze_flip_effect():
    """
    分析翻转对不同位置点的影响
    """
    print("=" * 80)
    print("水平翻转对fisheye投影的影响分析")
    print("=" * 80)
    
    # 测试几个典型点
    test_points = [
        # 中心点附近
        np.array([[0.0, 0.5, 1.0]]),      # 正下方
        np.array([[0.5, 0.5, 1.0]]),      # 右下方
        np.array([[-0.5, 0.5, 1.0]]),     # 左下方
        np.array([[0.0, 1.0, 1.0]]),      # 正下方更远
        np.array([[1.0, 0.0, 1.0]]),      # 正右方
        np.array([[-1.0, 0.0, 1.0]]),     # 正左方
    ]
    
    point_names = [
        "正下方(0,0.5,1)",
        "右下方(0.5,0.5,1)",
        "左下方(-0.5,0.5,1)",
        "正下方远(0,1,1)",
        "正右方(1,0,1)",
        "正左方(-1,0,1)",
    ]
    
    print("\n对比三种投影方式:")
    print("-" * 100)
    print(f"{'Point':<20} {'Original':<25} {'With Flip':<25} {'Negate X':<25}")
    print("-" * 100)
    
    cx = IMG_SIZE / 2
    
    for name, point in zip(point_names, test_points):
        p_orig = project_fisheye_original(point, IMG_SIZE, IMG_SIZE, FISHEYE_F)[0]
        p_flip = project_fisheye_with_flip(point, IMG_SIZE, IMG_SIZE, FISHEYE_F)[0]
        p_negx = project_fisheye_negate_x(point, IMG_SIZE, IMG_SIZE, FISHEYE_F)[0]
        
        orig_str = f"({p_orig[0]:.1f}, {p_orig[1]:.1f})" if p_orig[0] > 0 else "Invalid"
        flip_str = f"({p_flip[0]:.1f}, {p_flip[1]:.1f})" if p_flip[0] > 0 else "Invalid"
        negx_str = f"({p_negx[0]:.1f}, {p_negx[1]:.1f})" if p_negx[0] > 0 else "Invalid"
        
        print(f"{name:<20} {orig_str:<25} {flip_str:<25} {negx_str:<25}")
    
    print("\n" + "=" * 80)
    print("分析结论")
    print("=" * 80)
    
    print("""
观察：
1. 对于x=0的点（正下方），翻转不影响结果
2. 对于x!=0的点，翻转会改变x坐标
3. "With Flip"方法：u = img_w - u_orig (直接翻转像素坐标)
4. "Negate X"方法：在phi计算时取-x (在相机坐标系中翻转)

两种方法效果相同，都是处理图像水平翻转的正确方式。

如果用户观察到的是"向中心偏移"而不是"左右镜像"，
那么问题可能不只是翻转，还涉及其他因素。

让我们检查一下"向中心偏移"的具体含义：
- 如果r计算偏小 -> 点会更靠近中心
- 如果theta计算偏小 -> r = f*theta会偏小
- 如果相机位置计算有误 -> 点的距离会变化
""")


def visualize_projection_comparison():
    """
    可视化比较原始投影和翻转后的投影
    """
    print("\n" + "=" * 80)
    print("生成可视化比较图")
    print("=" * 80)
    
    output_dir = Path("data/bedlam_dual/fisheye_projection_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建一圈测试点
    img_orig = np.ones((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8) * 220
    img_flip = img_orig.copy()
    
    cx, cy = IMG_SIZE / 2, IMG_SIZE / 2
    
    # 绘制参考圆
    for r in [100, 200, 300, 400]:
        cv2.circle(img_orig, (int(cx), int(cy)), r, (200, 200, 200), 1)
        cv2.circle(img_flip, (int(cx), int(cy)), r, (200, 200, 200), 1)
    
    # 测试一圈点
    for angle in range(0, 360, 30):
        angle_rad = np.radians(angle)
        
        # 在相机坐标系中的点 (假设theta=45度，即离光轴45度)
        theta = np.radians(45)
        x = np.sin(theta) * np.cos(angle_rad)
        y = np.sin(theta) * np.sin(angle_rad)
        z = np.cos(theta)
        
        point = np.array([[x, y, z]])
        
        p_orig = project_fisheye_original(point, IMG_SIZE, IMG_SIZE, FISHEYE_F)[0]
        p_negx = project_fisheye_negate_x(point, IMG_SIZE, IMG_SIZE, FISHEYE_F)[0]
        
        if p_orig[0] > 0:
            cv2.circle(img_orig, (int(p_orig[0]), int(p_orig[1])), 8, (0, 0, 255), -1)
            cv2.putText(img_orig, f"{angle}", (int(p_orig[0])+10, int(p_orig[1])),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        if p_negx[0] > 0:
            cv2.circle(img_flip, (int(p_negx[0]), int(p_negx[1])), 8, (255, 0, 0), -1)
            cv2.putText(img_flip, f"{angle}", (int(p_negx[0])+10, int(p_negx[1])),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    cv2.putText(img_orig, "Original (no flip)", (20, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img_flip, "With X negation (for flip)", (20, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    combined = np.hstack([img_orig, img_flip])
    cv2.imwrite(str(output_dir / "flip_comparison.png"), combined)
    print(f"保存到: {output_dir}/flip_comparison.png")


def investigate_r_vs_theta():
    """
    检查是否theta计算有误导致r偏小
    """
    print("\n" + "=" * 80)
    print("检查theta计算")
    print("=" * 80)
    
    print("""
theta计算公式: theta = arccos(z / |v|)

其中 |v| = sqrt(x² + y² + z²)

如果点的位置计算有误：
1. 如果z被高估 -> theta偏小 -> r偏小 -> 向中心偏移 ✓
2. 如果|v|被低估 -> z/|v|偏大 -> theta偏小 -> r偏小 -> 向中心偏移 ✓

可能的原因：
- 相机位置偏移 (Head位置 + 0.20m * Head_Z)
  如果这个0.20m的偏移方向错误，会影响所有点的相对位置
  
- Head旋转矩阵计算错误
  如果Head_Z方向不正确，相机位置会偏移
  
- 相机外参(R_w2c, T_w2c)计算错误
  会导致所有点在相机坐标系中的位置错误
""")


if __name__ == "__main__":
    analyze_flip_effect()
    visualize_projection_comparison()
    investigate_r_vs_theta()
    
    print("\n" + "=" * 80)
    print("下一步建议")
    print("=" * 80)
    print("""
1. 确认水平翻转是否已正确处理
   - 查看preprocess脚本中的project_fisheye_ego函数
   - 查看是否有对应的翻转处理

2. 检查相机外参计算
   - compute_ego_camera_extrinsics函数
   - 特别是相机位置的计算 (head_pos + 0.20 * head_z)

3. 使用一个简单的已知case进行验证
   - 找一帧Head朝前、手臂伸直的sample
   - 手动计算期望的投影位置
   - 对比实际结果
""")
