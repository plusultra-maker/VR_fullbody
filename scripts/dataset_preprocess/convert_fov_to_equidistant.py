#!/usr/bin/env python3
"""
将 omnicv FOV 投影的 fisheye 图像转换为 Equidistant 投影的图像

原理：
- omnicv 使用 FOV 投影模型：r_fov = f * rd, 其中 rd 和 theta 是非线性关系
- Equidistant 投影模型：r_eq = f * theta (线性关系)

转换方法：
- 对于目标 Equidistant 图像中的每个像素，计算对应的 FOV 源图像坐标
- 使用 cv2.remap() 进行双线性插值

优点：
- 转换后的图像完全符合 Equidistant 模型
- 训练时可以使用简单的 r = f * theta 公式
- 公式可微分，支持梯度计算

Usage:
    python convert_fov_to_equidistant.py --input_dir /path/to/fov_images --output_dir /path/to/equidistant_images
    
    # 测试模式（处理少量图片验证）
    python convert_fov_to_equidistant.py --input_dir /path/to/fov_images --output_dir /path/to/test --test_mode --num_test 10
"""

import os
import sys
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


# ============================================================================
# FOV 投影模型参数
# ============================================================================
FOV_F = 326.0       # omnicv 焦距
FOV_W = 1.0         # omnicv FOV 参数
IMG_SIZE = 1024     # 图像尺寸
CX = CY = 512.0     # 图像中心


def compute_fov_lookup_table(n_points=2000):
    """
    计算 theta -> rd 的查找表
    
    FOV 模型的逆映射公式：
    theta = arccos(cos(rd) / sqrt(1 + (K-1)*sin²(rd)))
    其中 K = 1 / (4 * tan²(w/2))
    
    我们需要反过来：给定 theta，求 rd
    """
    K = 1.0 / (4 * np.tan(FOV_W / 2)**2)  # ≈ 0.8377 for w=1.0
    
    # 构建 rd -> theta 的表
    rd_table = np.linspace(0, 1.8, n_points)  # rd 范围 [0, 1.8] 覆盖 theta 接近 90°
    
    # 计算对应的 theta
    cos_rd = np.cos(rd_table)
    sin_rd_sq = np.sin(rd_table)**2
    
    # 避免除零
    denominator = np.sqrt(1 + (K - 1) * sin_rd_sq)
    cos_theta = cos_rd / denominator
    cos_theta = np.clip(cos_theta, -1, 1)
    theta_table = np.arccos(cos_theta)
    
    return theta_table, rd_table


def create_equidistant_remap(img_size=1024, f=326.0):
    """
    创建从 Equidistant 目标图像到 FOV 源图像的重映射表
    
    对于目标 Equidistant 图像中的每个像素 (u, v):
    1. 计算像素到中心的距离和方位角
    2. 使用 Equidistant 公式计算 theta: theta = r_eq / f
    3. 通过查找表得到 FOV 对应的 rd
    4. 计算 FOV 源图像中的坐标
    
    Returns:
        map_x, map_y: 重映射表，用于 cv2.remap()
    """
    cx = cy = img_size / 2.0
    
    # 创建目标图像的坐标网格
    u = np.arange(img_size, dtype=np.float32)
    v = np.arange(img_size, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # 计算每个像素到中心的距离和方位角
    dx = u_grid - cx
    dy = v_grid - cy
    r_eq = np.sqrt(dx**2 + dy**2)
    phi = np.arctan2(dy, dx)
    
    # Equidistant 投影：theta = r_eq / f
    theta = r_eq / f
    
    # 限制 theta 到有效范围 [0, π/2]（90° 视场角）
    theta = np.clip(theta, 0, np.pi / 2)
    
    # 使用查找表将 theta 转换为 rd
    theta_table, rd_table = compute_fov_lookup_table(n_points=2000)
    rd = np.interp(theta, theta_table, rd_table)
    
    # FOV 投影：r_fov = f * rd
    r_fov = f * rd
    
    # 计算 FOV 源图像中的坐标
    map_x = cx + r_fov * np.cos(phi)
    map_y = cy + r_fov * np.sin(phi)
    
    # 转换为 float32（cv2.remap 需要）
    map_x = map_x.astype(np.float32)
    map_y = map_y.astype(np.float32)
    
    return map_x, map_y


def create_circular_mask(img_size=1024):
    """
    创建圆形遮罩，将超出 FOV 180°（theta > 90°）的区域标记为无效
    
    对于 Equidistant 投影，有效区域是以图像中心为圆心、半径为 f * π/2 的圆
    实际上对于 f=326，半径 = 326 * π/2 ≈ 512，正好是图像的一半
    """
    cx = cy = img_size / 2.0
    u = np.arange(img_size, dtype=np.float32)
    v = np.arange(img_size, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # 计算到中心的距离
    r = np.sqrt((u_grid - cx)**2 + (v_grid - cy)**2)
    
    # 对于 Equidistant 投影，theta = r / f
    # 有效区域：theta <= π/2，即 r <= f * π/2
    max_radius = FOV_F * (np.pi / 2)  # ≈ 512.0
    
    # 创建遮罩：圆内为 True，圆外为 False
    mask = r <= max_radius
    
    return mask


def convert_single_image(img_path, output_path, map_x, map_y, circular_mask=None, save_as_jpg=True, jpg_quality=95):
    """
    转换单张图像
    
    Args:
        img_path: 输入图像路径
        output_path: 输出图像路径
        map_x, map_y: 重映射表
        circular_mask: 圆形遮罩（可选），用于将圆外区域设为黑色
        save_as_jpg: 是否保存为 JPG 格式
        jpg_quality: JPG 质量（1-100）
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return False, f"Failed to read: {img_path}"
    
    # 使用双线性插值进行重映射
    img_remapped = cv2.remap(img, map_x, map_y, 
                             interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
    
    # 应用圆形遮罩：将圆外区域设为黑色
    if circular_mask is not None:
        img_remapped[~circular_mask] = 0
    
    # 确保输出目录存在
    output_path = Path(output_path)
    os.makedirs(output_path.parent, exist_ok=True)
    
    # 保存（根据设置选择格式）
    if save_as_jpg:
        # 更改扩展名为 .jpg
        output_path = output_path.with_suffix('.jpg')
        cv2.imwrite(str(output_path), img_remapped, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
    else:
        cv2.imwrite(str(output_path), img_remapped)
    
    return True, None


def convert_images_batch(input_dir, output_dir, num_workers=8, test_mode=False, num_test=10, 
                         save_as_jpg=True, jpg_quality=95):
    """
    批量转换图像
    
    Args:
        input_dir: 输入目录（FOV 投影图像）
        output_dir: 输出目录（Equidistant 投影图像）
        num_workers: 并行处理的线程数
        test_mode: 是否为测试模式
        num_test: 测试模式下处理的图像数量
        save_as_jpg: 是否保存为 JPG 格式
        jpg_quality: JPG 质量（1-100）
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    # 扫描所有图像
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_dir.rglob(f'*{ext}'))
    
    print(f"Found {len(image_files)} images in {input_dir}")
    
    if test_mode:
        image_files = image_files[:num_test]
        print(f"Test mode: processing only {len(image_files)} images")
    
    if len(image_files) == 0:
        print("No images found!")
        return
    
    # 预计算重映射表
    print("Computing remap tables...")
    start_time = time.time()
    map_x, map_y = create_equidistant_remap(img_size=IMG_SIZE, f=FOV_F)
    circular_mask = create_circular_mask(img_size=IMG_SIZE)
    print(f"Remap tables computed in {time.time() - start_time:.2f}s")
    
    print(f"Output format: {'JPEG (quality={jpg_quality})' if save_as_jpg else 'PNG'}")
    
    # 转换图像
    print(f"Converting images with {num_workers} workers...")
    success_count = 0
    fail_count = 0
    
    def process_image(img_path):
        # 保持相对路径结构
        rel_path = img_path.relative_to(input_dir)
        output_path = output_dir / rel_path
        return convert_single_image(img_path, output_path, map_x, map_y, 
                                    circular_mask=circular_mask,
                                    save_as_jpg=save_as_jpg, 
                                    jpg_quality=jpg_quality)
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_image, img): img for img in image_files}
        
        for future in tqdm(as_completed(futures), total=len(image_files), desc="Converting"):
            success, error = future.result()
            if success:
                success_count += 1
            else:
                fail_count += 1
                print(f"Error: {error}")
    
    print(f"\nConversion complete:")
    print(f"  Success: {success_count}")
    print(f"  Failed: {fail_count}")
    print(f"  Output directory: {output_dir}")


def visualize_remap_difference(input_path, output_path=None, save_path=None):
    """
    可视化 FOV 和 Equidistant 投影的差异
    
    创建一个对比图，显示：
    1. 原始 FOV 图像
    2. 转换后的 Equidistant 图像
    3. 差异热图
    """
    import matplotlib.pyplot as plt
    
    # 计算重映射表
    map_x, map_y = create_equidistant_remap(img_size=IMG_SIZE, f=FOV_F)
    
    # 读取图像
    img_fov = cv2.imread(str(input_path))
    if img_fov is None:
        print(f"Failed to read: {input_path}")
        return
    
    img_fov = cv2.cvtColor(img_fov, cv2.COLOR_BGR2RGB)
    
    # 转换
    img_eq = cv2.remap(img_fov, map_x, map_y,
                       interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT,
                       borderValue=(0, 0, 0))
    
    # 计算径向位移图
    cx = cy = IMG_SIZE / 2.0
    u = np.arange(IMG_SIZE, dtype=np.float32)
    v = np.arange(IMG_SIZE, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    dx = u_grid - cx
    dy = v_grid - cy
    
    # 源坐标和目标坐标的径向距离
    r_target = np.sqrt(dx**2 + dy**2)
    r_source = np.sqrt((map_x - cx)**2 + (map_y - cy)**2)
    
    # 径向位移（正值表示向外拉伸）
    radial_displacement = r_target - r_source
    
    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    
    # 原始 FOV 图像
    axes[0, 0].imshow(img_fov)
    axes[0, 0].set_title('Original (FOV Projection)', fontsize=14)
    axes[0, 0].axis('off')
    
    # 转换后的 Equidistant 图像
    axes[0, 1].imshow(img_eq)
    axes[0, 1].set_title('Converted (Equidistant Projection)', fontsize=14)
    axes[0, 1].axis('off')
    
    # 径向位移热图
    im = axes[1, 0].imshow(radial_displacement, cmap='RdBu_r', vmin=-30, vmax=30)
    axes[1, 0].set_title('Radial Displacement (pixels)\nBlue: inward, Red: outward', fontsize=12)
    axes[1, 0].axis('off')
    plt.colorbar(im, ax=axes[1, 0], shrink=0.8)
    
    # 位移随半径变化的曲线
    r_flat = r_target.flatten()
    disp_flat = radial_displacement.flatten()
    
    # 按半径分组计算平均位移
    r_bins = np.linspace(0, 500, 50)
    disp_mean = []
    for i in range(len(r_bins) - 1):
        mask = (r_flat >= r_bins[i]) & (r_flat < r_bins[i+1])
        if np.sum(mask) > 0:
            disp_mean.append(np.mean(disp_flat[mask]))
        else:
            disp_mean.append(0)
    
    r_centers = (r_bins[:-1] + r_bins[1:]) / 2
    theta_deg = np.degrees(r_centers / FOV_F)
    
    axes[1, 1].plot(theta_deg, disp_mean, 'b-', linewidth=2)
    axes[1, 1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Angle from optical axis (degrees)', fontsize=12)
    axes[1, 1].set_ylabel('Radial displacement (pixels)', fontsize=12)
    axes[1, 1].set_title('Displacement vs Angle\n(Positive = outward stretch)', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim([0, 90])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()


def verify_projection_accuracy(n_test_points=100):
    """
    验证转换后的投影精度
    
    对于随机的 3D 点：
    1. 使用 FOV 公式投影到原始图像
    2. 使用重映射表转换坐标
    3. 使用 Equidistant 公式投影
    4. 比较误差
    """
    print("Verifying projection accuracy...")
    
    # 生成随机 3D 方向
    np.random.seed(42)
    theta = np.random.uniform(0, np.pi/2, n_test_points)  # [0, 90°]
    phi = np.random.uniform(0, 2*np.pi, n_test_points)    # [0, 360°]
    
    # 使用 FOV 投影
    theta_table, rd_table = compute_fov_lookup_table(n_points=2000)
    rd = np.interp(theta, theta_table, rd_table)
    r_fov = FOV_F * rd
    u_fov = CX + r_fov * np.cos(phi)
    v_fov = CY + r_fov * np.sin(phi)
    
    # 使用 Equidistant 投影
    r_eq = FOV_F * theta
    u_eq = CX + r_eq * np.cos(phi)
    v_eq = CY + r_eq * np.sin(phi)
    
    # 创建重映射表并转换 FOV 坐标到 Equidistant 空间
    map_x, map_y = create_equidistant_remap(img_size=IMG_SIZE, f=FOV_F)
    
    # 对于 FOV 图像中的点，找到它在 Equidistant 图像中的位置
    # 这需要反向映射...实际上我们的 remap 是 Eq -> FOV
    # 所以验证方式是：对于 Equidistant 图像中的点，检查它对应的 FOV 坐标是否正确
    
    # 验证：对于 Equidistant 坐标 (u_eq, v_eq)，remap 应该给出 (u_fov, v_fov)
    u_eq_int = np.clip(np.round(u_eq).astype(int), 0, IMG_SIZE-1)
    v_eq_int = np.clip(np.round(v_eq).astype(int), 0, IMG_SIZE-1)
    
    u_fov_from_map = map_x[v_eq_int, u_eq_int]
    v_fov_from_map = map_y[v_eq_int, u_eq_int]
    
    # 计算误差
    error_u = np.abs(u_fov_from_map - u_fov)
    error_v = np.abs(v_fov_from_map - v_fov)
    error_total = np.sqrt(error_u**2 + error_v**2)
    
    print(f"  Test points: {n_test_points}")
    print(f"  Mean error: {np.mean(error_total):.4f} pixels")
    print(f"  Max error: {np.max(error_total):.4f} pixels")
    print(f"  Error < 1px: {np.sum(error_total < 1) / n_test_points * 100:.1f}%")
    print(f"  Error < 0.5px: {np.sum(error_total < 0.5) / n_test_points * 100:.1f}%")
    
    return np.mean(error_total)


def analyze_remap_properties():
    """分析重映射的特性"""
    print("\n" + "="*60)
    print("Analyzing FOV to Equidistant Remap Properties")
    print("="*60)
    
    map_x, map_y = create_equidistant_remap(img_size=IMG_SIZE, f=FOV_F)
    
    cx = cy = IMG_SIZE / 2.0
    
    # 分析不同半径处的变换
    print("\n径向变换分析 (从 Equidistant 到 FOV):")
    print("-" * 50)
    print(f"{'Angle(°)':<10} {'r_eq(px)':<12} {'r_fov(px)':<12} {'Ratio':<10} {'Stretch':<10}")
    print("-" * 50)
    
    for theta_deg in [10, 20, 30, 45, 60, 75, 85, 90]:
        theta_rad = np.radians(theta_deg)
        r_eq = FOV_F * theta_rad
        
        if r_eq < IMG_SIZE/2:
            # 沿 x 轴方向检查
            u_eq = int(cx + r_eq)
            v_eq = int(cy)
            
            u_fov = map_x[v_eq, u_eq]
            v_fov = map_y[v_eq, u_eq]
            r_fov = np.sqrt((u_fov - cx)**2 + (v_fov - cy)**2)
            
            ratio = r_fov / r_eq if r_eq > 0 else 0
            stretch = (r_eq - r_fov)  # 正值表示 Equidistant 更大（向外拉伸）
            
            print(f"{theta_deg:<10} {r_eq:<12.2f} {r_fov:<12.2f} {ratio:<10.4f} {stretch:+.2f}px")
    
    print("\n关键观察:")
    print("  - Ratio < 1 表示 Equidistant 的半径比 FOV 大")
    print("  - 这意味着转换会将图像向外拉伸")
    print("  - 小角度处拉伸最大（~9%），大角度处接近相同")


def main():
    parser = argparse.ArgumentParser(description='Convert FOV fisheye images to Equidistant projection')
    parser.add_argument('--input_dir', type=str, help='Input directory with FOV projection images')
    parser.add_argument('--output_dir', type=str, help='Output directory for Equidistant projection images')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of parallel workers')
    parser.add_argument('--test_mode', action='store_true', help='Test mode: process only a few images')
    parser.add_argument('--num_test', type=int, default=10, help='Number of images in test mode')
    parser.add_argument('--save_as_jpg', action='store_true', default=True, help='Save as JPEG (default: True)')
    parser.add_argument('--save_as_png', action='store_true', help='Save as PNG instead of JPEG')
    parser.add_argument('--jpg_quality', type=int, default=95, help='JPEG quality (1-100, default: 95)')
    parser.add_argument('--analyze', action='store_true', help='Analyze remap properties')
    parser.add_argument('--verify', action='store_true', help='Verify projection accuracy')
    parser.add_argument('--visualize', type=str, help='Path to image for visualization')
    parser.add_argument('--vis_save', type=str, help='Path to save visualization')
    
    args = parser.parse_args()
    
    if args.analyze:
        analyze_remap_properties()
        return
    
    if args.verify:
        verify_projection_accuracy(n_test_points=1000)
        return
    
    if args.visualize:
        visualize_remap_difference(args.visualize, save_path=args.vis_save)
        return
    
    if args.input_dir and args.output_dir:
        # 如果指定了 --save_as_png，则不保存为 jpg
        save_as_jpg = not args.save_as_png
        convert_images_batch(
            args.input_dir, 
            args.output_dir,
            num_workers=args.num_workers,
            test_mode=args.test_mode,
            num_test=args.num_test,
            save_as_jpg=save_as_jpg,
            jpg_quality=args.jpg_quality
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
