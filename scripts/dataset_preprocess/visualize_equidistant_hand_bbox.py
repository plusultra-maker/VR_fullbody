#!/usr/bin/env python3
"""
可视化Equidistant Hand BBox和新增字段的检查工具

检查内容：
1. Gender记录
2. BBox归一化表示 (3rd view human + hand)
3. Equidistant Hand BBox (theta/phi球面坐标)
4. Visibility数值
5. Ego Camera Pose

同时可视化：
- Equidistant Hand BBox在ego图像上的绘制
- 尝试Equidistant crop和重建
"""

import os
import sys
import pickle
import numpy as np
import cv2
from pathlib import Path
import argparse

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def theta_phi_to_pixel(theta, phi, img_w=1024, img_h=1024, f=326.0):
    """将theta/phi转换为像素坐标"""
    cx, cy = img_w / 2.0, img_h / 2.0
    r = f * theta
    u = cx + r * np.cos(phi)
    v = cy + r * np.sin(phi)
    return u, v


def draw_equidistant_bbox(img, bbox_equid, color=(0, 255, 0), thickness=2, f=326.0):
    """
    绘制Equidistant手部bbox（修正版：两条平行直线 + 两个圆弧，弧形区域）
    
    新的几何表示（考虑cos(theta)压缩）：
    - 左右边界：两条平行于半径方向的直线（间距=delta_pixel_perp）
    - 上下边界：两个同心圆弧（径向间距=delta_pixel_radial）
    - 比例关系：delta_pixel_perp / delta_pixel_radial = 1 / cos(theta)
    
    这样在投影平面上是一个弧形区域，反投影到球面上才是近似正方形。
    
    输出正方形的朝向：
    - 上方向 = 沿半径向外（远离图像中心）
    - 左右方向 = 垂直于半径
    """
    if bbox_equid is None or not bbox_equid.get('valid', False):
        return img
    
    theta_c = bbox_equid['theta_center']
    phi_c = bbox_equid['phi_center']  # 这也是半径方向
    delta_theta = bbox_equid['delta_theta']
    
    # ⭐ 获取径向和横向的不同尺寸
    delta_pixel_radial = bbox_equid.get('delta_pixel_radial', delta_theta * f)
    delta_pixel_perp = bbox_equid.get('delta_pixel_perp', delta_pixel_radial)
    
    # 获取r_center（如果有的话），否则从theta_c计算
    r_center = bbox_equid.get('r_center', theta_c * f)
    
    H, W = img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    
    n_samples = 30  # 每条边采样30个点
    
    # 半径方向和垂直方向的单位向量
    rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
    perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])
    
    # ========================================
    # 边1: 内侧圆弧（r = r_center - delta_pixel_radial，同心圆）
    # ========================================
    edge1_pts = []
    r_inner = r_center - delta_pixel_radial
    if r_inner > 0:
        for i in range(n_samples):
            t = (i / (n_samples - 1)) * 2 - 1  # t从-1到1
            # 沿半径方向移动r_inner，沿垂直方向移动t * delta_pixel_perp
            u = cx + r_inner * rad_dir[0] + t * delta_pixel_perp * perp_dir[0]
            v = cy + r_inner * rad_dir[1] + t * delta_pixel_perp * perp_dir[1]
            if 0 <= u < W and 0 <= v < H:
                edge1_pts.append((int(u), int(v)))
    
    # ========================================
    # 边2: 右侧直线（平行于半径，d = +delta_pixel_perp）
    # ========================================
    edge2_pts = []
    for i in range(n_samples):
        t = (i / (n_samples - 1)) * 2 - 1  # t从-1到1
        r = r_center + t * delta_pixel_radial  # 沿半径方向从内到外
        if r > 0:
            # 沿半径方向移动r，沿垂直方向移动+delta_pixel_perp
            u = cx + r * rad_dir[0] + delta_pixel_perp * perp_dir[0]
            v = cy + r * rad_dir[1] + delta_pixel_perp * perp_dir[1]
            if 0 <= u < W and 0 <= v < H:
                edge2_pts.append((int(u), int(v)))
    
    # ========================================
    # 边3: 外侧圆弧（r = r_center + delta_pixel_radial，同心圆）
    # ========================================
    edge3_pts = []
    r_outer = r_center + delta_pixel_radial
    for i in range(n_samples):
        t = 1 - (i / (n_samples - 1)) * 2  # t从1到-1（反向）
        u = cx + r_outer * rad_dir[0] + t * delta_pixel_perp * perp_dir[0]
        v = cy + r_outer * rad_dir[1] + t * delta_pixel_perp * perp_dir[1]
        if 0 <= u < W and 0 <= v < H:
            edge3_pts.append((int(u), int(v)))
    
    # ========================================
    # 边4: 左侧直线（平行于半径，d = -delta_pixel_perp）
    # ========================================
    edge4_pts = []
    for i in range(n_samples):
        t = 1 - (i / (n_samples - 1)) * 2  # t从1到-1（反向，从外到内）
        r = r_center + t * delta_pixel_radial
        if r > 0:
            u = cx + r * rad_dir[0] - delta_pixel_perp * perp_dir[0]
            v = cy + r * rad_dir[1] - delta_pixel_perp * perp_dir[1]
            if 0 <= u < W and 0 <= v < H:
                edge4_pts.append((int(u), int(v)))
    
    # 绘制4条边
    for pts in [edge1_pts, edge2_pts, edge3_pts, edge4_pts]:
        if len(pts) >= 2:
            for i in range(len(pts) - 1):
                cv2.line(img, pts[i], pts[i+1], color, thickness)
    
    # 绘制中心点
    center_u = cx + r_center * rad_dir[0]
    center_v = cy + r_center * rad_dir[1]
    if 0 <= center_u < W and 0 <= center_v < H:
        cv2.circle(img, (int(center_u), int(center_v)), 5, color, -1)
    
    # 绘制半径方向的指示线（从中心点向外的短线，表示"上"方向）
    arrow_len = min(30, delta_pixel_radial * 0.5)
    arrow_u = center_u + arrow_len * rad_dir[0]
    arrow_v = center_v + arrow_len * rad_dir[1]
    if 0 <= arrow_u < W and 0 <= arrow_v < H:
        cv2.arrowedLine(img, (int(center_u), int(center_v)), 
                       (int(arrow_u), int(arrow_v)), color, thickness)
    
    return img


def equidistant_crop_hand(ego_img, bbox_equid, output_size=256, f=326.0):
    """
    基于Equidistant手部bbox进行crop并规整化为正方形（修正版）
    
    新的几何表示：
    - 使用平行于半径的直线和同心圆定义bbox
    - 输出正方形的朝向：上 = 沿半径向外
    
    映射逻辑：
    - 输出图像的y轴（从上到下）对应沿半径方向（从外到内）
    - 输出图像的x轴（从左到右）对应垂直于半径方向
    
    ⭐ 修正：使用delta_pixel_radial和delta_pixel_perp而非统一的delta_pixel
    """
    if bbox_equid is None or not bbox_equid.get('valid', False):
        return None
    
    phi_c = bbox_equid['phi_center']  # 半径方向
    delta_theta = bbox_equid['delta_theta']
    
    # ⭐ 获取像素尺寸（支持新旧两种格式）
    # 新格式：delta_pixel_radial 和 delta_pixel_perp
    # 旧格式：delta_pixel
    delta_pixel_radial = bbox_equid.get('delta_pixel_radial', 
                                         bbox_equid.get('delta_pixel', delta_theta * f))
    delta_pixel_perp = bbox_equid.get('delta_pixel_perp', 
                                       bbox_equid.get('delta_pixel', delta_theta * f))
    r_center = bbox_equid.get('r_center', bbox_equid['theta_center'] * f)
    
    H, W = ego_img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    
    # 半径方向和垂直方向的单位向量
    rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
    perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])
    
    # 创建输出图像的采样网格
    # u_out: x轴，从-1到1，对应垂直于半径方向
    # v_out: y轴，从-1到1，对应沿半径方向（-1=外侧=上，1=内侧=下）
    u_out = np.linspace(-1, 1, output_size)
    v_out = np.linspace(-1, 1, output_size)
    uu, vv = np.meshgrid(u_out, v_out)
    
    # ⭐ 映射到原图坐标（使用分别的radial和perp尺寸）
    # 沿半径方向的偏移：-vv * delta_pixel_radial（负号使得输出图像上方对应远离中心）
    # 垂直方向的偏移：uu * delta_pixel_perp
    r_sample = r_center - vv * delta_pixel_radial  # 注意负号
    perp_sample = uu * delta_pixel_perp
    
    # 计算原图像素坐标
    x_sample = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
    y_sample = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]
    
    # 使用cv2.remap进行双线性插值
    map_x = x_sample.astype(np.float32)
    map_y = y_sample.astype(np.float32)
    
    cropped = cv2.remap(ego_img, map_x, map_y, cv2.INTER_LINEAR, 
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    return cropped


def visualize_sample(sample, pov_img_dir, third_img_dir, output_dir, sample_idx):
    """可视化单个样本"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 打印字段信息
    print(f"\n{'='*60}")
    print(f"Sample {sample_idx}")
    print(f"{'='*60}")
    
    # 1. Gender
    print(f"\n[Gender]")
    print(f"  Gender: {sample.get('gender', 'N/A')}")
    
    # 2. 3rd View BBox归一化
    print(f"\n[3rd View BBox Normalization]")
    bbox_3rd_norm = sample.get('bbox_3rd_norm')
    if bbox_3rd_norm:
        print(f"  Human BBox (norm): center=({bbox_3rd_norm['center_x']:.4f}, {bbox_3rd_norm['center_y']:.4f}), "
              f"size=({bbox_3rd_norm['width']:.4f}, {bbox_3rd_norm['height']:.4f})")
    
    left_hand_3rd_norm = sample.get('left_hand_bbox_3rd_norm')
    if left_hand_3rd_norm:
        print(f"  Left Hand (norm): center=({left_hand_3rd_norm['center_x']:.4f}, {left_hand_3rd_norm['center_y']:.4f}), "
              f"size=({left_hand_3rd_norm['width']:.4f}, {left_hand_3rd_norm['height']:.4f})")
    
    right_hand_3rd_norm = sample.get('right_hand_bbox_3rd_norm')
    if right_hand_3rd_norm:
        print(f"  Right Hand (norm): center=({right_hand_3rd_norm['center_x']:.4f}, {right_hand_3rd_norm['center_y']:.4f}), "
              f"size=({right_hand_3rd_norm['width']:.4f}, {right_hand_3rd_norm['height']:.4f})")
    
    # 3. Equidistant Hand BBox
    print(f"\n[Equidistant Hand BBox (theta/phi)]")
    left_equid = sample.get('bbox_ego_left_hand_equid')
    if left_equid and left_equid.get('valid'):
        print(f"  Left Hand:")
        print(f"    theta_center = {left_equid['theta_center']:.4f} rad ({np.degrees(left_equid['theta_center']):.2f}°)")
        print(f"    phi_center = {left_equid['phi_center']:.4f} rad ({np.degrees(left_equid['phi_center']):.2f}°)")
        print(f"    delta_theta = {left_equid['delta_theta']:.4f} rad ({np.degrees(left_equid['delta_theta']):.2f}°)")
    else:
        print(f"  Left Hand: Invalid or not found")
    
    right_equid = sample.get('bbox_ego_right_hand_equid')
    if right_equid and right_equid.get('valid'):
        print(f"  Right Hand:")
        print(f"    theta_center = {right_equid['theta_center']:.4f} rad ({np.degrees(right_equid['theta_center']):.2f}°)")
        print(f"    phi_center = {right_equid['phi_center']:.4f} rad ({np.degrees(right_equid['phi_center']):.2f}°)")
        print(f"    delta_theta = {right_equid['delta_theta']:.4f} rad ({np.degrees(right_equid['delta_theta']):.2f}°)")
    else:
        print(f"  Right Hand: Invalid or not found")
    
    # 4. Visibility
    print(f"\n[Visibility]")
    print(f"  3rd view: Left={sample.get('left_hand_visibility_3rd', 0):.3f}, Right={sample.get('right_hand_visibility_3rd', 0):.3f}")
    print(f"  Ego view: Left={sample.get('left_hand_visibility_ego', 0):.3f}, Right={sample.get('right_hand_visibility_ego', 0):.3f}")
    
    # 5. Ego Camera Pose
    print(f"\n[Ego Camera Pose]")
    ego_cam_pose = sample.get('ego_camera_pose')
    if ego_cam_pose:
        print(f"  Position: {ego_cam_pose['position']}")
        print(f"  Rotation (rotvec): {ego_cam_pose['rotation_rotvec']}")
    else:
        print(f"  Not available")
    
    # ========== 可视化图像 ==========
    
    # 加载Ego图像
    ego_img_path = os.path.join(pov_img_dir, sample['pov_img_path'])
    if not os.path.exists(ego_img_path):
        print(f"Warning: Ego image not found: {ego_img_path}")
        return
    
    ego_img = cv2.imread(ego_img_path)
    if ego_img is None:
        print(f"Warning: Failed to read ego image: {ego_img_path}")
        return
    
    # 绘制Equidistant hand bbox
    ego_vis = ego_img.copy()
    
    if left_equid and left_equid.get('valid'):
        ego_vis = draw_equidistant_bbox(ego_vis, left_equid, color=(0, 255, 0), thickness=2)
        cv2.putText(ego_vis, 'Left Hand (Equid)', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    if right_equid and right_equid.get('valid'):
        ego_vis = draw_equidistant_bbox(ego_vis, right_equid, color=(0, 0, 255), thickness=2)
        cv2.putText(ego_vis, 'Right Hand (Equid)', (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # 添加visibility信息
    vis_text_y = 90
    cv2.putText(ego_vis, f'L_vis={sample.get("left_hand_visibility_ego", 0):.2f}', 
               (10, vis_text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(ego_vis, f'R_vis={sample.get("right_hand_visibility_ego", 0):.2f}', 
               (10, vis_text_y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # 保存Ego可视化
    ego_vis_path = os.path.join(output_dir, f'sample_{sample_idx:03d}_ego_equid_bbox.jpg')
    cv2.imwrite(ego_vis_path, ego_vis)
    
    # ========== Equidistant Crop测试 ==========
    
    if left_equid and left_equid.get('valid'):
        left_crop = equidistant_crop_hand(ego_img, left_equid, output_size=256)
        if left_crop is not None:
            left_crop_path = os.path.join(output_dir, f'sample_{sample_idx:03d}_left_hand_crop.jpg')
            cv2.imwrite(left_crop_path, left_crop)
    
    if right_equid and right_equid.get('valid'):
        right_crop = equidistant_crop_hand(ego_img, right_equid, output_size=256)
        if right_crop is not None:
            right_crop_path = os.path.join(output_dir, f'sample_{sample_idx:03d}_right_hand_crop.jpg')
            cv2.imwrite(right_crop_path, right_crop)
    
    print(f"\n✅ Visualization saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Visualize Equidistant Hand BBox')
    parser.add_argument('--pkl', type=str, required=True, help='Input PKL file')
    parser.add_argument('--pov_img_dir', type=str, required=True, help='POV image directory')
    parser.add_argument('--third_img_dir', type=str, required=True, help='3rd view image directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    # 加载PKL
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"Total samples: {len(data_list)}")
    
    # 可视化前N个样本
    num_vis = min(args.num_samples, len(data_list))
    print(f"Visualizing first {num_vis} samples...")
    
    for i in range(num_vis):
        visualize_sample(data_list[i], args.pov_img_dir, args.third_img_dir, 
                        args.output_dir, i)
    
    # 生成HTML索引
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Equidistant Hand BBox Visualization</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
            h1 { color: #333; }
            .sample { margin: 30px 0; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            .sample h2 { color: #666; margin-top: 0; }
            .images { display: flex; gap: 10px; flex-wrap: wrap; }
            .images img { max-width: 400px; border: 1px solid #ddd; }
            .info { margin: 10px 0; font-family: monospace; font-size: 14px; }
        </style>
    </head>
    <body>
        <h1>🎯 Equidistant Hand BBox Visualization</h1>
        <p>检查内容：Gender, BBox归一化, Equidistant Hand BBox (theta/phi), Visibility</p>
    """
    
    for i in range(num_vis):
        html_content += f"""
        <div class="sample">
            <h2>Sample {i}</h2>
            <div class="images">
                <div>
                    <h3>Ego View with Equidistant BBox</h3>
                    <img src="sample_{i:03d}_ego_equid_bbox.jpg" alt="Ego View">
                </div>
                <div>
                    <h3>Left Hand Crop</h3>
                    <img src="sample_{i:03d}_left_hand_crop.jpg" alt="Left Hand Crop" onerror="this.style.display='none'">
                </div>
                <div>
                    <h3>Right Hand Crop</h3>
                    <img src="sample_{i:03d}_right_hand_crop.jpg" alt="Right Hand Crop" onerror="this.style.display='none'">
                </div>
            </div>
        </div>
        """
    
    html_content += """
    </body>
    </html>
    """
    
    html_path = os.path.join(args.output_dir, 'index.html')
    with open(html_path, 'w') as f:
        f.write(html_content)
    
    print(f"\n{'='*60}")
    print(f"✅ All visualizations complete!")
    print(f"{'='*60}")
    print(f"HTML Report: {html_path}")
    print(f"")


if __name__ == '__main__':
    main()
