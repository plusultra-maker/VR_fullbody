#!/usr/bin/env python3
"""
可视化 Equidistant Hand Crop 效果

检查 CropHandImagesEquidistant pipeline 是否正确地从 equidistant 图像中裁剪手部区域。
"""

import os
import sys
import cv2
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm


def equidistant_crop_hand(img, bbox_equid, equidistant_cfg, output_size=128):
    """
    从 equidistant 图像中裁剪手部区域 (修正版：与预处理脚本一致)
    
    ⭐⭐⭐ 几何逻辑（与preprocess脚本一致）：
    - bbox定义：两条平行于半径的直线 + 两个同心圆
    - 使用像素空间的delta_pixel_radial和delta_pixel_perp
    - 朝向：上 = 沿半径向外（远离图像中心）
    
    Args:
        img: 输入图像 (H, W, 3)
        bbox_equid: (7,) array [theta_c, phi_c, delta_theta, delta_pixel_radial, delta_pixel_perp, r_center, cos_theta]
        equidistant_cfg: dict with focal_length, center_x, center_y
        output_size: 输出图像大小
    
    Returns:
        cropped_img: (output_size, output_size, 3)
    """
    # 提取参数
    theta_center = bbox_equid[0]
    phi_center = bbox_equid[1]  # 半径方向的角度
    delta_theta = bbox_equid[2]
    
    f = equidistant_cfg['focal_length']
    cx = equidistant_cfg['center_x']
    cy = equidistant_cfg['center_y']
    
    # ⭐ 关键：使用像素空间的尺寸，而非角度
    if len(bbox_equid) >= 6:
        delta_pixel_radial = bbox_equid[3]  # 径向尺寸（像素）
        delta_pixel_perp = bbox_equid[4]    # 横向尺寸（像素）
        r_center = bbox_equid[5]            # 中心到图像中心的距离（像素）
    else:
        # Fallback: 从角度计算
        delta_pixel_radial = delta_theta * f
        delta_pixel_perp = delta_theta * f
        r_center = theta_center * f
    
    # Validate
    if delta_pixel_radial <= 0 or delta_pixel_perp <= 0 or r_center <= 0:
        return np.zeros((output_size, output_size, 3), dtype=np.uint8)
    
    # ⭐ 半径方向和垂直方向的单位向量
    rad_dir = np.array([np.cos(phi_center), np.sin(phi_center)])
    perp_dir = np.array([-np.sin(phi_center), np.cos(phi_center)])
    
    # 创建输出图像的采样网格
    # u_out: x轴（列），从-1到1，对应垂直于半径方向
    # v_out: y轴（行），从-1到1，对应沿半径方向
    # 朝向规则：输出图像的上方对应远离中心方向
    u_out = np.linspace(-1, 1, output_size)
    v_out = np.linspace(-1, 1, output_size)
    uu, vv = np.meshgrid(u_out, v_out)
    
    # ⭐ 映射到原图坐标（与预处理脚本一致）
    # 沿半径方向的偏移：-vv * delta_pixel_radial（负号使得输出图像上方对应远离中心）
    # 垂直方向的偏移：uu * delta_pixel_perp
    r_sample = r_center - vv * delta_pixel_radial  # 注意负号
    perp_sample = uu * delta_pixel_perp
    
    # 计算原图像素坐标
    x_sample = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
    y_sample = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]
    
    # Remap
    map_x = x_sample.astype(np.float32)
    map_y = y_sample.astype(np.float32)
    
    cropped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    return cropped


def load_dataset_samples(pkl_path, num_samples=20):
    """Load samples from PKL file."""
    print(f"\n📂 Loading samples from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    else:
        data_list = data
    
    print(f"   Total samples: {len(data_list)}")
    
    # Sample evenly + filter for valid equidistant bbox
    valid_samples = []
    for item in data_list:
        # Check if at least one hand has valid equidistant bbox
        left_valid = False
        right_valid = False
        
        if 'bbox_ego_left_hand_equid' in item:
            bbox = item['bbox_ego_left_hand_equid']
            if isinstance(bbox, dict):
                left_valid = bbox.get('valid', False)
            elif isinstance(bbox, np.ndarray) and bbox.sum() != 0:
                left_valid = True
        
        if 'bbox_ego_right_hand_equid' in item:
            bbox = item['bbox_ego_right_hand_equid']
            if isinstance(bbox, dict):
                right_valid = bbox.get('valid', False)
            elif isinstance(bbox, np.ndarray) and bbox.sum() != 0:
                right_valid = True
        
        if left_valid or right_valid:
            valid_samples.append(item)
    
    print(f"   Valid samples (with equidistant bbox): {len(valid_samples)}")
    
    # Sample evenly
    if len(valid_samples) <= num_samples:
        samples = valid_samples
    else:
        step = len(valid_samples) // num_samples
        indices = list(range(0, len(valid_samples), step))[:num_samples]
        samples = [valid_samples[i] for i in indices]
    
    print(f"   Selected {len(samples)} samples for visualization")
    
    return samples


def visualize_sample(sample, equidistant_cfg, output_dir, idx):
    """Visualize one sample."""
    
    # Load original ego image
    ego_img_path = sample['pov_img_path']
    if not os.path.isabs(ego_img_path):
        ego_img_path = os.path.join('/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego', ego_img_path)
    
    if not os.path.exists(ego_img_path):
        print(f"   ⚠️  Image not found: {ego_img_path}")
        return None
    
    original_ego_img = cv2.imread(ego_img_path)
    if original_ego_img is None:
        print(f"   ⚠️  Failed to load: {ego_img_path}")
        return None
    
    original_ego_img_rgb = cv2.cvtColor(original_ego_img, cv2.COLOR_BGR2RGB)
    
    # Extract bbox info
    bbox_left_dict = sample.get('bbox_ego_left_hand_equid')
    bbox_right_dict = sample.get('bbox_ego_right_hand_equid')
    
    # Convert dict to array if needed
    def dict_to_array(bbox_dict):
        if isinstance(bbox_dict, dict) and bbox_dict.get('valid', False):
            return np.array([
                bbox_dict['theta_center'],
                bbox_dict['phi_center'],
                bbox_dict['delta_theta'],
                bbox_dict.get('delta_pixel_radial', bbox_dict['delta_theta'] * 326.0),
                bbox_dict.get('delta_pixel_perp', bbox_dict['delta_theta'] * 326.0),
                bbox_dict.get('r_center', 0.0),
                bbox_dict.get('cos_theta', 1.0),
            ], dtype=np.float32), True
        elif isinstance(bbox_dict, np.ndarray) and bbox_dict.sum() != 0:
            return bbox_dict, True
        return None, False
    
    bbox_left, left_valid = dict_to_array(bbox_left_dict)
    bbox_right, right_valid = dict_to_array(bbox_right_dict)
    
    # Crop hands
    left_hand_crop = None
    right_hand_crop = None
    
    if left_valid and bbox_left is not None:
        try:
            left_hand_crop = equidistant_crop_hand(original_ego_img_rgb, bbox_left, equidistant_cfg, 128)
        except Exception as e:
            print(f"   ⚠️  Left hand crop failed: {e}")
    
    if right_valid and bbox_right is not None:
        try:
            right_hand_crop = equidistant_crop_hand(original_ego_img_rgb, bbox_right, equidistant_cfg, 128)
        except Exception as e:
            print(f"   ⚠️  Right hand crop failed: {e}")
    
    if left_hand_crop is None and right_hand_crop is None:
        return None
    
    # Create visualization
    fig = plt.figure(figsize=(20, 6))
    
    # 1. Original Ego Image with markers
    ax1 = plt.subplot(1, 4, 1)
    
    # Draw bbox centers
    h, w = original_ego_img.shape[:2]
    cx, cy = w // 2, h // 2
    f = equidistant_cfg['focal_length']
    
    vis_img = original_ego_img_rgb.copy()
    
    if left_valid and bbox_left is not None:
        theta_c, phi_c = bbox_left[0], bbox_left[1]
        r = f * theta_c
        px = int(cx + r * np.cos(phi_c))
        py = int(cy + r * np.sin(phi_c))
        cv2.circle(vis_img, (px, py), 10, (255, 0, 0), -1)
        cv2.putText(vis_img, 'L', (px-5, py+5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    if right_valid and bbox_right is not None:
        theta_c, phi_c = bbox_right[0], bbox_right[1]
        r = f * theta_c
        px = int(cx + r * np.cos(phi_c))
        py = int(cy + r * np.sin(phi_c))
        cv2.circle(vis_img, (px, py), 10, (0, 255, 0), -1)
        cv2.putText(vis_img, 'R', (px-5, py+5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    ax1.imshow(vis_img)
    ax1.set_title('Original Ego Image + BBox Centers', fontsize=12)
    ax1.axis('off')
    
    # 2. Left Hand Crop
    ax2 = plt.subplot(1, 4, 2)
    if left_hand_crop is not None:
        ax2.imshow(left_hand_crop)
        ax2.set_title(f'Left Hand Crop (Equidistant)', fontsize=12)
    else:
        ax2.text(0.5, 0.5, 'No Valid Crop', ha='center', va='center', fontsize=14)
        ax2.set_title('Left Hand Crop', fontsize=12)
    ax2.axis('off')
    
    # 3. Right Hand Crop
    ax3 = plt.subplot(1, 4, 3)
    if right_hand_crop is not None:
        ax3.imshow(right_hand_crop)
        ax3.set_title(f'Right Hand Crop (Equidistant)', fontsize=12)
    else:
        ax3.text(0.5, 0.5, 'No Valid Crop', ha='center', va='center', fontsize=14)
        ax3.set_title('Right Hand Crop', fontsize=12)
    ax3.axis('off')
    
    # 4. BBox Info
    ax4 = plt.subplot(1, 4, 4)
    ax4.axis('off')
    
    info_text = "Equidistant BBox Info:\n\n"
    
    if left_valid and bbox_left is not None:
        info_text += "Left Hand:\n"
        info_text += f"  theta_c: {bbox_left[0]:.4f} rad\n"
        info_text += f"  phi_c: {bbox_left[1]:.4f} rad\n"
        info_text += f"  delta_θ: {bbox_left[2]:.4f} rad\n"
        info_text += f"  Δr: {bbox_left[3]:.2f} px\n"
        info_text += f"  Δ⊥: {bbox_left[4]:.2f} px\n"
        info_text += f"  r_center: {bbox_left[5]:.2f}\n"
        info_text += f"  cos(θ): {bbox_left[6]:.4f}\n"
    else:
        info_text += "Left Hand: Invalid\n"
    
    info_text += "\n"
    
    if right_valid and bbox_right is not None:
        info_text += "Right Hand:\n"
        info_text += f"  theta_c: {bbox_right[0]:.4f} rad\n"
        info_text += f"  phi_c: {bbox_right[1]:.4f} rad\n"
        info_text += f"  delta_θ: {bbox_right[2]:.4f} rad\n"
        info_text += f"  Δr: {bbox_right[3]:.2f} px\n"
        info_text += f"  Δ⊥: {bbox_right[4]:.2f} px\n"
        info_text += f"  r_center: {bbox_right[5]:.2f}\n"
        info_text += f"  cos(θ): {bbox_right[6]:.4f}\n"
    else:
        info_text += "Right Hand: Invalid\n"
    
    ax4.text(0.05, 0.95, info_text, fontsize=10, family='monospace',
             verticalalignment='top', transform=ax4.transAxes)
    
    plt.tight_layout()
    
    # Save
    output_path = os.path.join(output_dir, f'sample_{idx:04d}.png')
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    return output_path


def main():
    # Config
    pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train_debug.pkl'
    output_dir = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_equidistant_hand_crop_debug'
    num_samples = 20
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("🎨 Visualizing Equidistant Hand Crop")
    print("=" * 80)
    
    # Load samples
    samples = load_dataset_samples(pkl_path, num_samples)
    
    # Equidistant config
    equidistant_cfg = {
        'focal_length': 326.0,
        'image_width': 1024,
        'image_height': 1024,
        'center_x': 512.0,
        'center_y': 512.0,
    }
    
    print(f"\n🖼️  Processing {len(samples)} samples...")
    success_count = 0
    
    for idx, sample in enumerate(tqdm(samples, desc="Visualizing")):
        output_path = visualize_sample(sample, equidistant_cfg, output_dir, idx)
        if output_path:
            success_count += 1
    
    print(f"\n✅ Visualization complete!")
    print(f"   Output directory: {output_dir}")
    print(f"   Successfully visualized: {success_count}/{len(samples)} samples")
    
    # Generate HTML index
    html_path = os.path.join(output_dir, 'index.html')
    with open(html_path, 'w') as f:
        f.write('<html><head><title>Equidistant Hand Crop Visualization</title></head><body>\n')
        f.write('<h1>Equidistant Hand Crop Visualization</h1>\n')
        f.write(f'<p>Total samples: {success_count}</p>\n')
        
        for idx in range(success_count):
            img_file = f'sample_{idx:04d}.png'
            if os.path.exists(os.path.join(output_dir, img_file)):
                f.write(f'<div style="margin: 20px 0;">\n')
                f.write(f'<h3>Sample {idx}</h3>\n')
                f.write(f'<img src="{img_file}" style="max-width: 100%; border: 1px solid #ccc;"><br>\n')
                f.write(f'</div>\n')
        
        f.write('</body></html>\n')
    
    print(f"   HTML index: {html_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
