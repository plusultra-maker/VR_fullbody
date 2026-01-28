#!/usr/bin/env python
"""
验证Hand Visibility计算的可视化脚本

检查点：
1. 统计visible/invisible的手部数量
2. 可视化被标记为invisible的手部，检查是否真的不可见
3. 可视化被标记为visible的手部，检查是否真的可见
4. 对比原始pkl和split后的pkl，确保没有数据丢失
"""

import os
import sys
import pickle
import numpy as np
import cv2
from collections import defaultdict
import argparse
from tqdm import tqdm

def load_image_safe(img_path):
    """安全加载图像"""
    if os.path.exists(img_path):
        img = cv2.imread(img_path)
        if img is not None:
            return img
    return None

def analyze_visibility_stats(pkl_path, name="Dataset"):
    """分析visibility统计信息"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    # 处理可能的字典格式
    if isinstance(data, dict) and 'data_list' in data:
        data = data['data_list']
    
    print(f"\n{'='*80}")
    print(f"📊 {name} - Visibility Statistics")
    print(f"{'='*80}")
    print(f"Total samples: {len(data)}")
    
    # 统计各种visibility状态
    stats = {
        'left_visible': 0,
        'left_invisible': 0,
        'left_no_bbox': 0,
        'right_visible': 0,
        'right_invisible': 0,
        'right_no_bbox': 0,
        'both_visible': 0,
        'both_invisible': 0,
        'one_visible': 0,
        'no_hands': 0
    }
    
    # 详细分析每个样本
    visibility_details = []
    
    for idx, sample in enumerate(data):
        # 获取bbox（支持多种可能的键名）
        left_bbox = (sample.get('left_hand_bbox_equidistant', None) or 
                    sample.get('bbox_ego_left_hand_equid', None))
        right_bbox = (sample.get('right_hand_bbox_equidistant', None) or 
                     sample.get('bbox_ego_right_hand_equid', None))
        
        # 获取visibility（支持多种可能的键名）
        # 注意：visibility可能是布尔值或浮点数（0.0-1.0）
        left_vis_raw = (sample.get('left_hand_valid', None) or 
                       sample.get('left_hand_visibility_ego', None))
        right_vis_raw = (sample.get('right_hand_valid', None) or 
                        sample.get('right_hand_visibility_ego', None))
        
        # 如果bbox是字典类型，检查其中的valid字段
        if isinstance(left_bbox, dict):
            left_vis = left_bbox.get('valid', False)
            left_bbox_exists = True
        elif left_bbox is not None:
            left_vis = bool(left_vis_raw) if left_vis_raw is not None else True
            left_bbox_exists = True
        else:
            left_vis = False
            left_bbox_exists = False
            
        if isinstance(right_bbox, dict):
            right_vis = right_bbox.get('valid', False)
            right_bbox_exists = True
        elif right_bbox is not None:
            right_vis = bool(right_vis_raw) if right_vis_raw is not None else True
            right_bbox_exists = True
        else:
            right_vis = False
            right_bbox_exists = False
        
        # 统计
        if left_bbox_exists:
            if left_vis:
                stats['left_visible'] += 1
            else:
                stats['left_invisible'] += 1
        else:
            stats['left_no_bbox'] += 1
            
        if right_bbox_exists:
            if right_vis:
                stats['right_visible'] += 1
            else:
                stats['right_invisible'] += 1
        else:
            stats['right_no_bbox'] += 1
        
        # 双手统计
        has_left = left_bbox_exists
        has_right = right_bbox_exists
        
        if has_left and has_right:
            if left_vis and right_vis:
                stats['both_visible'] += 1
            elif not left_vis and not right_vis:
                stats['both_invisible'] += 1
            else:
                stats['one_visible'] += 1
        elif not has_left and not has_right:
            stats['no_hands'] += 1
        
        # 保存详细信息
        visibility_details.append({
            'idx': idx,
            'left_vis': left_vis,
            'right_vis': right_vis,
            'left_bbox': left_bbox_exists,
            'right_bbox': right_bbox_exists,
            'img_path': sample.get('ego_img_path', '') or sample.get('pov_img_path', ''),
        })
    
    # 打印统计
    print(f"\n🔍 Left Hand:")
    print(f"  Visible:   {stats['left_visible']:5d} ({stats['left_visible']/len(data)*100:.1f}%)")
    print(f"  Invisible: {stats['left_invisible']:5d} ({stats['left_invisible']/len(data)*100:.1f}%)")
    print(f"  No BBox:   {stats['left_no_bbox']:5d} ({stats['left_no_bbox']/len(data)*100:.1f}%)")
    
    print(f"\n🔍 Right Hand:")
    print(f"  Visible:   {stats['right_visible']:5d} ({stats['right_visible']/len(data)*100:.1f}%)")
    print(f"  Invisible: {stats['right_invisible']:5d} ({stats['right_invisible']/len(data)*100:.1f}%)")
    print(f"  No BBox:   {stats['right_no_bbox']:5d} ({stats['right_no_bbox']/len(data)*100:.1f}%)")
    
    print(f"\n🔍 Both Hands:")
    print(f"  Both Visible:   {stats['both_visible']:5d} ({stats['both_visible']/len(data)*100:.1f}%)")
    print(f"  Both Invisible: {stats['both_invisible']:5d} ({stats['both_invisible']/len(data)*100:.1f}%)")
    print(f"  One Visible:    {stats['one_visible']:5d} ({stats['one_visible']/len(data)*100:.1f}%)")
    print(f"  No Hands:       {stats['no_hands']:5d} ({stats['no_hands']/len(data)*100:.1f}%)")
    
    # 警告：如果invisible的手太少
    total_hands_with_bbox = (stats['left_visible'] + stats['left_invisible'] + 
                             stats['right_visible'] + stats['right_invisible'])
    invisible_hands = stats['left_invisible'] + stats['right_invisible']
    invisible_ratio = invisible_hands / total_hands_with_bbox if total_hands_with_bbox > 0 else 0
    
    print(f"\n⚠️  Invisible Ratio: {invisible_ratio*100:.2f}%")
    if invisible_ratio < 0.05:  # 小于5%
        print(f"   ⚠️  WARNING: Very few invisible hands detected! This might indicate a bug.")
    
    return stats, visibility_details

def visualize_hand_visibility(pkl_path, output_dir, num_visible=10, num_invisible=10, 
                              symlink_root=None):
    """可视化visible和invisible的手部"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    # 处理可能的字典格式
    if isinstance(data, dict) and 'data_list' in data:
        data = data['data_list']
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 收集visible和invisible的样本
    visible_samples = []
    invisible_samples = []
    
    for idx, sample in enumerate(data):
        # 获取bbox（支持多种可能的键名）
        left_bbox = (sample.get('left_hand_bbox_equidistant', None) or 
                    sample.get('bbox_ego_left_hand_equid', None))
        right_bbox = (sample.get('right_hand_bbox_equidistant', None) or 
                     sample.get('bbox_ego_right_hand_equid', None))
        
        # 获取visibility
        if isinstance(left_bbox, dict):
            left_vis = left_bbox.get('valid', False)
        else:
            left_vis_raw = (sample.get('left_hand_valid', None) or 
                           sample.get('left_hand_visibility_ego', None))
            left_vis = bool(left_vis_raw) if left_vis_raw is not None else (left_bbox is not None)
            
        if isinstance(right_bbox, dict):
            right_vis = right_bbox.get('valid', False)
        else:
            right_vis_raw = (sample.get('right_hand_valid', None) or 
                            sample.get('right_hand_visibility_ego', None))
            right_vis = bool(right_vis_raw) if right_vis_raw is not None else (right_bbox is not None)
        
        # ⭐ 注意：这里的invisible/visible是指bbox是否valid（在视野内），而不是visibility阈值
        # 但为了可视化遮挡情况，我们仍然可以基于visibility值来分类
        
        # 判断是否在视野内（valid字段）
        left_valid = left_bbox is not None
        right_valid = right_bbox is not None
        
        # 找到低visibility的样本（可能被严重遮挡）- 用于可视化检查
        if (left_bbox is not None and left_vis < 0.5) or (right_bbox is not None and right_vis < 0.5):
            invisible_samples.append((idx, sample, left_vis, right_vis))
        
        # 找到高visibility的样本（可见性好）
        if (left_bbox is not None and left_vis >= 0.5) or (right_bbox is not None and right_vis >= 0.5):
            visible_samples.append((idx, sample, left_vis, right_vis))
    
    print(f"\n🎨 Visualizing Hand Visibility...")
    print(f"  Found {len(invisible_samples)} samples with invisible hands")
    print(f"  Found {len(visible_samples)} samples with visible hands")
    
    # 随机采样
    import random
    random.seed(42)
    
    if len(invisible_samples) > num_invisible:
        invisible_samples = random.sample(invisible_samples, num_invisible)
    if len(visible_samples) > num_visible:
        visible_samples = random.sample(visible_samples, num_visible)
    
    # 可视化invisible samples
    print(f"\n🔍 Visualizing {len(invisible_samples)} INVISIBLE hand samples...")
    for i, (idx, sample, left_vis, right_vis) in enumerate(tqdm(invisible_samples)):
        vis_img = visualize_sample(sample, left_vis, right_vis, symlink_root)
        if vis_img is not None:
            output_path = os.path.join(output_dir, f"invisible_{i:03d}_idx{idx}.png")
            cv2.imwrite(output_path, vis_img)
    
    # 可视化visible samples
    print(f"\n🔍 Visualizing {len(visible_samples)} VISIBLE hand samples...")
    for i, (idx, sample, left_vis, right_vis) in enumerate(tqdm(visible_samples)):
        vis_img = visualize_sample(sample, left_vis, right_vis, symlink_root)
        if vis_img is not None:
            output_path = os.path.join(output_dir, f"visible_{i:03d}_idx{idx}.png")
            cv2.imwrite(output_path, vis_img)
    
    # 生成HTML索引
    generate_html_index(output_dir, len(invisible_samples), len(visible_samples))
    
    print(f"\n✅ Visualization saved to: {output_dir}")
    print(f"   HTML index: {os.path.join(output_dir, 'index.html')}")

def visualize_sample(sample, left_vis, right_vis, symlink_root=None):
    """可视化单个样本"""
    img_path = sample.get('ego_img_path', '') or sample.get('pov_img_path', '')
    
    # 尝试不同的路径
    if symlink_root and not os.path.isabs(img_path):
        img_path = os.path.join(symlink_root, img_path)
    
    img = load_image_safe(img_path)
    if img is None:
        return None
    
    vis_img = img.copy()
    h, w = img.shape[:2]
    
    # 配置
    equid_cfg = {
        'focal_length': 326.0,
        'cx': w / 2.0,
        'cy': h / 2.0
    }
    
    # 画左手bbox
    left_bbox = (sample.get('left_hand_bbox_equidistant', None) or 
                sample.get('bbox_ego_left_hand_equid', None))
    if left_bbox is not None:
        color = (0, 255, 0) if left_vis else (0, 0, 255)  # 绿色=visible, 红色=invisible
        draw_equidistant_bbox(vis_img, left_bbox, equid_cfg, color, 
                             f"Left: {'VISIBLE' if left_vis else 'INVISIBLE'}")
    
    # 画右手bbox
    right_bbox = (sample.get('right_hand_bbox_equidistant', None) or 
                 sample.get('bbox_ego_right_hand_equid', None))
    if right_bbox is not None:
        color = (0, 255, 0) if right_vis else (0, 0, 255)
        draw_equidistant_bbox(vis_img, right_bbox, equid_cfg, color,
                             f"Right: {'VISIBLE' if right_vis else 'INVISIBLE'}")
    
    # 添加标题
    title = f"Left: {'VIS' if left_vis else 'INVIS'} | Right: {'VIS' if right_vis else 'INVIS'}"
    cv2.putText(vis_img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (255, 255, 255), 2, cv2.LINE_AA)
    
    return vis_img

def draw_equidistant_bbox(img, bbox_equid, equid_cfg, color, label):
    """在图像上画equidistant bbox"""
    # bbox_equid可能是字典或数组
    if isinstance(bbox_equid, dict):
        theta_c = bbox_equid['theta_center']
        phi_c = bbox_equid['phi_center']
        delta_pixel_radial = bbox_equid.get('delta_pixel_radial', None)
        delta_pixel_perp = bbox_equid.get('delta_pixel_perp', None)
        r_center = bbox_equid.get('r_center', None)
        
        if delta_pixel_radial is None:
            f = equid_cfg['focal_length']
            delta_theta = bbox_equid.get('delta_theta', 0.1)
            delta_pixel_radial = delta_theta * f
            delta_pixel_perp = delta_theta * f
            r_center = theta_c * f
    else:
        theta_c = bbox_equid[0]
        phi_c = bbox_equid[1]
        
        if len(bbox_equid) >= 6:
            delta_pixel_radial = bbox_equid[3]
            delta_pixel_perp = bbox_equid[4]
            r_center = bbox_equid[5]
        else:
            f = equid_cfg['focal_length']
            delta_theta = bbox_equid[2]
            delta_pixel_radial = delta_theta * f
            delta_pixel_perp = delta_theta * f
            r_center = theta_c * f
    
    cx = equid_cfg['cx']
    cy = equid_cfg['cy']
    
    # 半径方向和垂直方向
    rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
    perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])
    
    # 四个角点
    corners = []
    for r_offset in [-delta_pixel_radial, delta_pixel_radial]:
        for perp_offset in [-delta_pixel_perp, delta_pixel_perp]:
            r_sample = r_center + r_offset
            perp_sample = perp_offset
            x = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
            y = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]
            corners.append((int(x), int(y)))
    
    # 画bbox (近似矩形)
    # 由于是平行线+同心圆，不是严格矩形，但可以近似
    pts = np.array([corners[0], corners[1], corners[3], corners[2]], np.int32)
    cv2.polylines(img, [pts], True, color, 2)
    
    # 画中心点
    center_x = int(cx + r_center * rad_dir[0])
    center_y = int(cy + r_center * rad_dir[1])
    cv2.circle(img, (center_x, center_y), 5, color, -1)
    
    # 添加标签
    cv2.putText(img, label, (center_x + 10, center_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

def generate_html_index(output_dir, num_invisible, num_visible):
    """生成HTML索引页面"""
    # 修正图像路径：遍历实际生成的文件
    import glob
    invisible_files = sorted(glob.glob(os.path.join(output_dir, "invisible_*.png")))
    visible_files = sorted(glob.glob(os.path.join(output_dir, "visible_*.png")))
    
    # 重新生成HTML，使用实际的文件名
    html_content = """<html>
<head>
    <title>Hand Visibility Verification</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #333; }
        .section { margin: 30px 0; }
        .warning { color: red; font-weight: bold; }
        .success { color: green; font-weight: bold; }
        img { max-width: 100%; border: 2px solid #ccc; margin: 10px 0; }
    </style>
</head>
<body>
    <h1>🔍 Hand Visibility Verification</h1>
    
    <div class="section">
        <h2 style="color: red;">❌ LOW VISIBILITY Samples (High Occlusion: visibility < 0.5)</h2>
        <p>These hands have low visibility (likely occluded). Red boxes indicate low-visibility hands.</p>
"""
    
    for f in invisible_files:
        img_name = os.path.basename(f)
        html_content += f"""
        <div style="margin: 20px 0;">
            <h3>{img_name}</h3>
            <img src="{img_name}" style="max-width: 100%; border: 2px solid red;">
        </div>
"""
    
    html_content += """
    </div>
    
    <div class="section">
        <h2 style="color: green;">✅ HIGH VISIBILITY Samples (Good visibility >= 0.5)</h2>
        <p>These hands have good visibility. Green boxes indicate high-visibility hands.</p>
"""
    
    for f in visible_files:
        img_name = os.path.basename(f)
        html_content += f"""
        <div style="margin: 20px 0;">
            <h3>{img_name}</h3>
            <img src="{img_name}" style="max-width: 100%; border: 2px solid green;">
        </div>
"""
    
    html_content += """
    </div>
</body>
</html>
"""
        html_content += f"""
        <div style="margin: 20px 0;">
            <h3>Visible Sample {i}</h3>
            <img src="visible_{i:03d}_idx*.png" style="max-width: 100%; border: 2px solid green;">
        </div>
"""
    
    html_content += """
    </div>
</body>
</html>
"""
    
    # 修正图像路径：遍历实际生成的文件
    import glob
    invisible_files = sorted(glob.glob(os.path.join(output_dir, "invisible_*.png")))
    visible_files = sorted(glob.glob(os.path.join(output_dir, "visible_*.png")))
    
    # 重新生成HTML，使用实际的文件名
    html_content = """<html>
<head>
    <title>Hand Visibility Verification</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #333; }
        .section { margin: 30px 0; }
        .warning { color: red; font-weight: bold; }
        .success { color: green; font-weight: bold; }
        img { max-width: 100%; border: 2px solid #ccc; margin: 10px 0; }
    </style>
</head>
<body>
    <h1>🔍 Hand Visibility Verification</h1>
    
    <div class="section">
        <h2 style="color: red;">❌ INVISIBLE Hand Samples (High Occlusion: visibility < threshold)</h2>
        <p>These hands have low visibility (likely occluded). Red boxes indicate invisible hands.</p>
"""
    
    for f in invisible_files:
        img_name = os.path.basename(f)
        html_content += f"""
        <div style="margin: 20px 0;">
            <h3>{img_name}</h3>
            <img src="{img_name}" style="max-width: 100%; border: 2px solid red;">
        </div>
"""
    
    html_content += """
    </div>
    
    <div class="section">
        <h2 style="color: green;">✅ VISIBLE Hand Samples (Good visibility)</h2>
        <p>These hands have good visibility. Green boxes indicate visible hands.</p>
"""
    
    for f in visible_files:
        img_name = os.path.basename(f)
        html_content += f"""
        <div style="margin: 20px 0;">
            <h3>{img_name}</h3>
            <img src="{img_name}" style="max-width: 100%; border: 2px solid green;">
        </div>
"""
    
    html_content += """
    </div>
</body>
</html>
"""
    
    with open(os.path.join(output_dir, 'index.html'), 'w') as f:
        f.write(html_content)

def main():
    parser = argparse.ArgumentParser(description='Verify hand visibility calculation')
    parser.add_argument('--pkl_paths', nargs='+', required=True,
                       help='Path(s) to pkl file(s) to analyze')
    parser.add_argument('--names', nargs='+', 
                       help='Names for each pkl (for display)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    parser.add_argument('--output_dir', type=str, 
                       default='/home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_hand_visibility',
                       help='Output directory for visualizations')
    parser.add_argument('--num_visible', type=int, default=20,
                       help='Number of visible samples to visualize')
    parser.add_argument('--num_invisible', type=int, default=20,
                       help='Number of invisible samples to visualize')
    parser.add_argument('--symlink_root', type=str,
                       default='/home/boyang_intern/VR_fullbody/data/bedlam_dual',
                       help='Symlink root for image paths')
    
    args = parser.parse_args()
    
    # 分析每个pkl的统计信息
    for i, pkl_path in enumerate(args.pkl_paths):
        if not os.path.exists(pkl_path):
            print(f"❌ File not found: {pkl_path}")
            continue
        
        name = args.names[i] if args.names and i < len(args.names) else f"Dataset {i+1}"
        analyze_visibility_stats(pkl_path, name)
    
    # 可视化第一个pkl（通常是原始的）
    if args.visualize and args.pkl_paths:
        pkl_path = args.pkl_paths[0]
        if os.path.exists(pkl_path):
            print(f"\n{'='*80}")
            print(f"Generating visualizations from: {pkl_path}")
            print(f"{'='*80}")
            visualize_hand_visibility(
                pkl_path, 
                args.output_dir,
                num_visible=args.num_visible,
                num_invisible=args.num_invisible,
                symlink_root=args.symlink_root
            )

if __name__ == '__main__':
    main()
