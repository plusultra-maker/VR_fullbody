#!/usr/bin/env python3
"""
可视化手部离图片中心较远的样本（theta较大）

用于验证修正后的Equidistant Hand BBox在边缘区域的表现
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

# Import visualization functions
from visualize_equidistant_hand_bbox import (
    draw_equidistant_bbox, 
    equidistant_crop_hand,
    visualize_sample
)


def find_far_hand_samples(pkl_path, num_samples=10, min_theta_deg=None, max_theta_deg=80.0):
    """
    找出手部离图片中心较远的样本（theta较大）
    
    ⭐ 新增过滤：只保留所有hand joints都在fisheye视野内的样本
    
    Args:
        pkl_path: PKL文件路径
        num_samples: 需要的样本数量（如果设置了min_theta_deg则忽略）
        min_theta_deg: 最小theta角度（度数，例如70表示70度）
        max_theta_deg: 最大theta角度（度数，默认80度，避免极端情况）
    
    Returns:
        list: [(sample_idx, max_theta, hand_type), ...]
    """
    print(f"Loading PKL: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    # Handle both list and dict formats
    data_list = data if isinstance(data, list) else data.get('data_list', data)
    print(f"Total samples: {len(data_list)}")
    
    # 计算每个样本的最大theta（左右手中的最大值）
    # ⭐ 同时检查所有joints是否都在视野内
    samples_with_theta = []
    
    for idx, sample in enumerate(data_list):
        left_equid = sample.get('bbox_ego_left_hand_equid')
        right_equid = sample.get('bbox_ego_right_hand_equid')
        
        max_theta = -1
        hand_type = None
        all_joints_visible = False
        
        # 检查左手
        if left_equid and left_equid.get('valid'):
            left_theta = left_equid['theta_center']
            # 检查所有左手joints是否在视野内（theta < π/2）
            left_joints_2d = sample.get('joints_2d_ego')  # (55, 2)
            if left_joints_2d is not None:
                # 左手关节：wrist(20) + fingers(25-39)
                left_hand_indices = [20] + list(range(25, 40))
                left_hand_joints = left_joints_2d[left_hand_indices]
                # 检查是否都可见（不是[-1, -1]）
                left_all_visible = np.all(left_hand_joints[:, 0] >= 0)
            else:
                left_all_visible = True  # 如果没有2D joints，假设可见
            
            if left_theta > max_theta and left_all_visible:
                max_theta = left_theta
                hand_type = 'left'
                all_joints_visible = True
        
        # 检查右手
        if right_equid and right_equid.get('valid'):
            right_theta = right_equid['theta_center']
            # 检查所有右手joints是否在视野内
            right_joints_2d = sample.get('joints_2d_ego')
            if right_joints_2d is not None:
                # 右手关节：wrist(21) + fingers(40-54)
                right_hand_indices = [21] + list(range(40, 55))
                right_hand_joints = right_joints_2d[right_hand_indices]
                right_all_visible = np.all(right_hand_joints[:, 0] >= 0)
            else:
                right_all_visible = True
            
            if right_theta > max_theta and right_all_visible:
                max_theta = right_theta
                hand_type = 'right'
                all_joints_visible = True
        
        # 只添加所有joints都可见的样本
        if max_theta > 0 and all_joints_visible:
            theta_deg = np.degrees(max_theta)
            # 过滤掉超过max_theta_deg的极端情况
            if theta_deg <= max_theta_deg:
                samples_with_theta.append((idx, max_theta, hand_type))
    
    # 按theta降序排序
    samples_with_theta.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n找到 {len(samples_with_theta)} 个有效样本")
    
    # 根据阈值或数量筛选
    if min_theta_deg is not None:
        min_theta_rad = np.radians(min_theta_deg)
        top_samples = [(idx, theta, hand) for idx, theta, hand in samples_with_theta if theta >= min_theta_rad]
        print(f"\n找到 {len(top_samples)} 个样本的theta >= {min_theta_deg}°:")
        for i, (idx, theta, hand) in enumerate(top_samples, 1):
            print(f"  {i}. Sample {idx}: theta={theta:.4f} rad ({np.degrees(theta):.2f}°), {hand} hand")
    else:
        top_samples = samples_with_theta[:num_samples]
        print(f"\n最大theta的前{num_samples}个样本：")
        for i, (idx, theta, hand) in enumerate(top_samples, 1):
            print(f"  {i}. Sample {idx}: theta={theta:.4f} rad ({np.degrees(theta):.2f}°), {hand} hand")
    
    return top_samples


def main():
    parser = argparse.ArgumentParser(description='Visualize far hand samples')
    parser.add_argument('--pkl', type=str, required=True, help='Input PKL file')
    parser.add_argument('--pov_img_dir', type=str, required=True, help='POV image directory')
    parser.add_argument('--third_img_dir', type=str, required=True, help='3rd view image directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to visualize (ignored if --min_theta is set)')
    parser.add_argument('--min_theta', type=float, default=None, help='Minimum theta in degrees (e.g., 70 for 70°)')
    parser.add_argument('--max_theta', type=float, default=80.0, help='Maximum theta in degrees (default 80°, avoids extreme cases)')
    
    args = parser.parse_args()
    
    # 找出theta最大的样本
    far_samples = find_far_hand_samples(args.pkl, args.num_samples, args.min_theta, args.max_theta)
    
    if len(far_samples) == 0:
        print("No valid samples found!")
        return
    
    # 加载完整数据
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data if isinstance(data, list) else data.get('data_list', data)
    
    # 可视化这些样本
    print(f"\n开始可视化...")
    for i, (sample_idx, theta, hand_type) in enumerate(far_samples):
        print(f"\nVisualizing sample {sample_idx} ({i+1}/{len(far_samples)})")
        visualize_sample(
            data_list[sample_idx], 
            args.pov_img_dir, 
            args.third_img_dir, 
            args.output_dir, 
            sample_idx
        )
    
    # 生成HTML索引
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Far Hand Samples Visualization</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
            h1 {{ color: #333; }}
            .sample {{ margin: 30px 0; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            .sample h2 {{ color: #666; margin-top: 0; }}
            .images {{ display: flex; gap: 10px; flex-wrap: wrap; }}
            .images img {{ max-width: 400px; border: 1px solid #ddd; }}
            .info {{ margin: 10px 0; font-family: monospace; font-size: 14px; }}
            .theta-info {{ color: #d9534f; font-weight: bold; }}
        </style>
    </head>
    <body>
        <h1>🎯 Far Hand Samples (High Theta) Visualization</h1>
        <p>这些样本的手部离图片中心较远（theta较大），用于验证修正后的几何逻辑在边缘区域的表现</p>
        <p>Visibility参数：<code>sample_ratio=1.0, dist_thresh_2d=8px, depth_thresh=15cm</code></p>
    """
    
    for i, (sample_idx, theta, hand_type) in enumerate(far_samples):
        html_content += f"""
        <div class="sample">
            <h2>Sample {sample_idx}</h2>
            <div class="info theta-info">
                Max Theta: {theta:.4f} rad ({np.degrees(theta):.2f}°) - {hand_type.upper()} hand
            </div>
            <div class="images">
                <div>
                    <h3>Ego View with Equidistant BBox</h3>
                    <img src="sample_{sample_idx:03d}_ego_equid_bbox.jpg" alt="Ego View">
                </div>
                <div>
                    <h3>Left Hand Crop</h3>
                    <img src="sample_{sample_idx:03d}_left_hand_crop.jpg" alt="Left Hand Crop" onerror="this.style.display='none'">
                </div>
                <div>
                    <h3>Right Hand Crop</h3>
                    <img src="sample_{sample_idx:03d}_right_hand_crop.jpg" alt="Right Hand Crop" onerror="this.style.display='none'">
                </div>
            </div>
        </div>
        """
    
    html_content += """
    </body>
    </html>
    """
    
    html_path = os.path.join(args.output_dir, 'index_far_hands.html')
    with open(html_path, 'w') as f:
        f.write(html_content)
    
    print(f"\n{'='*60}")
    print(f"✅ All visualizations complete!")
    print(f"{'='*60}")
    print(f"HTML Report: {html_path}")
    print(f"")


if __name__ == '__main__':
    main()
