"""
对比PKL中的3D关节点与实际图像

功能：
1. 加载图像和对应的3D关节点
2. 使用鱼眼相机模型将3D投影到2D
3. 在图像上绘制投影点
4. 并排显示：原图 + 带投影的图 + 3D骨架

用法：
python scripts/visualization_script/compare_3d_joints_with_image.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --img_prefix /DATA/boyang_data/BEDLAM_images/train_images_eccv/train_images_eccv \
    --camera_param mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json \
    --sample_indices 0 100 500 \
    --output_dir visualizations/3d_joint_check
"""

import argparse
import pickle
import numpy as np
import cv2
import os
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_fisheye_camera(camera_param_path):
    """加载鱼眼相机参数"""
    with open(camera_param_path, 'r') as f:
        camera_params = json.load(f)
    return camera_params


def fisheye_project(joints_3d, camera_params):
    """
    使用鱼眼相机模型投影3D点到2D
    
    Args:
        joints_3d: (N, 3) 3D关节点坐标
        camera_params: 相机参数字典
    
    Returns:
        joints_2d: (N, 2) 2D投影坐标
    """
    # 提取相机参数
    k1 = camera_params.get('k1', 0)
    k2 = camera_params.get('k2', 0)
    k3 = camera_params.get('k3', 0)
    k4 = camera_params.get('k4', 0)
    fx = camera_params.get('fx', 600)
    fy = camera_params.get('fy', 600)
    cx = camera_params.get('cx', 512)
    cy = camera_params.get('cy', 512)
    
    joints_2d = []
    
    for joint in joints_3d:
        x, y, z = joint
        
        if z <= 0:
            # 点在相机后面，标记为无效
            joints_2d.append([-1, -1])
            continue
        
        # 计算到光轴的距离
        r = np.sqrt(x**2 + y**2 + z**2)
        
        if r < 1e-6:
            joints_2d.append([cx, cy])
            continue
        
        # 计算入射角
        theta = np.arctan2(np.sqrt(x**2 + y**2), z)
        
        # 鱼眼畸变模型 (equidistant)
        theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + 
                           k3 * theta**6 + k4 * theta**8)
        
        # 归一化坐标
        if theta < 1e-6:
            scale = 1.0
        else:
            scale = theta_d / np.sqrt(x**2 + y**2)
        
        x_n = x * scale
        y_n = y * scale
        
        # 投影到像素坐标
        u = fx * x_n + cx
        v = fy * y_n + cy
        
        joints_2d.append([u, v])
    
    return np.array(joints_2d)


def get_mo2cap2_skeleton():
    """Mo2Cap2 15关节的骨架连接"""
    connections = [
        (0, 1), (0, 2), (0, 3),  # pelvis to hips and spine
        (1, 4), (2, 5),  # hips to knees
        (3, 6), (6, 9),  # spine chain
        (4, 7), (5, 8),  # knees to ankles
        (7, 10), (8, 11),  # ankles to feet
        (9, 12),  # spine to neck
        (12, 13), (12, 14),  # neck to collars
    ]
    
    joint_names = [
        'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee',
        'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
        'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar'
    ]
    
    return connections, joint_names


def draw_skeleton_on_image(img, joints_2d, connections, color=(0, 255, 0), thickness=2):
    """在图像上绘制骨架"""
    img_copy = img.copy()
    
    # 绘制骨骼连接
    for start_idx, end_idx in connections:
        if (start_idx < len(joints_2d) and end_idx < len(joints_2d)):
            pt1 = joints_2d[start_idx]
            pt2 = joints_2d[end_idx]
            
            # 检查点是否有效（在图像内）
            if (pt1[0] >= 0 and pt1[1] >= 0 and 
                pt2[0] >= 0 and pt2[1] >= 0 and
                pt1[0] < img.shape[1] and pt1[1] < img.shape[0] and
                pt2[0] < img.shape[1] and pt2[1] < img.shape[0]):
                
                cv2.line(img_copy, 
                        (int(pt1[0]), int(pt1[1])),
                        (int(pt2[0]), int(pt2[1])),
                        color, thickness)
    
    # 绘制关节点
    for i, (x, y) in enumerate(joints_2d):
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            cv2.circle(img_copy, (int(x), int(y)), 4, (255, 0, 0), -1)
            # 添加关节编号
            cv2.putText(img_copy, str(i), (int(x)+5, int(y)-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    return img_copy


def visualize_3d_skeleton(joints_3d, connections, joint_names, title="3D Skeleton"):
    """可视化3D骨架"""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制骨骼连接
    for start_idx, end_idx in connections:
        if start_idx < len(joints_3d) and end_idx < len(joints_3d):
            xs = [joints_3d[start_idx, 0], joints_3d[end_idx, 0]]
            ys = [joints_3d[start_idx, 1], joints_3d[end_idx, 1]]
            zs = [joints_3d[start_idx, 2], joints_3d[end_idx, 2]]
            ax.plot(xs, ys, zs, 'b-', linewidth=2, alpha=0.6)
    
    # 绘制关节点
    ax.scatter(joints_3d[:, 0], joints_3d[:, 1], joints_3d[:, 2],
              c='red', marker='o', s=50, alpha=0.8)
    
    # 标注关节名称
    for i, name in enumerate(joint_names):
        if i < len(joints_3d):
            ax.text(joints_3d[i, 0], joints_3d[i, 1], joints_3d[i, 2],
                   f"{i}:{name}", fontsize=7)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    
    # 设置相同的坐标轴范围
    max_range = np.array([
        joints_3d[:, 0].max() - joints_3d[:, 0].min(),
        joints_3d[:, 1].max() - joints_3d[:, 1].min(),
        joints_3d[:, 2].max() - joints_3d[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (joints_3d[:, 0].max() + joints_3d[:, 0].min()) * 0.5
    mid_y = (joints_3d[:, 1].max() + joints_3d[:, 1].min()) * 0.5
    mid_z = (joints_3d[:, 2].max() + joints_3d[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True, help='PKL annotation file')
    parser.add_argument('--img_prefix', required=True, help='Image root directory')
    parser.add_argument('--camera_param', default='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json',
                       help='Fisheye camera parameter file')
    parser.add_argument('--sample_indices', type=int, nargs='+', default=[0, 100, 500],
                       help='Sample indices to visualize')
    parser.add_argument('--output_dir', default='visualizations/3d_joint_check',
                       help='Output directory')
    parser.add_argument('--joint_type', default='mo2cap2_local_joints',
                       help='Joint type to use')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载PKL
    print(f"📂 Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    else:
        data_list = data
    
    print(f"✅ Loaded {len(data_list)} samples")
    
    # 加载相机参数
    print(f"📷 Loading camera params: {args.camera_param}")
    camera_params = load_fisheye_camera(args.camera_param)
    
    # 获取骨架连接
    connections, joint_names = get_mo2cap2_skeleton()
    
    # 处理每个样本
    for idx in args.sample_indices:
        if idx >= len(data_list):
            print(f"⚠️  Index {idx} out of range")
            continue
        
        print(f"\n{'='*80}")
        print(f"Processing sample #{idx}")
        print(f"{'='*80}")
        
        sample = data_list[idx]
        
        # 获取图像路径
        img_path = os.path.join(args.img_prefix, sample['img_path'])
        print(f"📷 Image: {img_path}")
        
        # 加载图像
        if not os.path.exists(img_path):
            print(f"❌ Image not found: {img_path}")
            continue
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ Failed to load image")
            continue
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"  Image shape: {img.shape}")
        
        # 获取3D关节点
        if args.joint_type not in sample:
            print(f"❌ '{args.joint_type}' not found in sample")
            continue
        
        joints_3d = sample[args.joint_type]
        print(f"🦴 3D joints shape: {joints_3d.shape}")
        print(f"  Range: X=[{joints_3d[:, 0].min():.3f}, {joints_3d[:, 0].max():.3f}], "
              f"Y=[{joints_3d[:, 1].min():.3f}, {joints_3d[:, 1].max():.3f}], "
              f"Z=[{joints_3d[:, 2].min():.3f}, {joints_3d[:, 2].max():.3f}]")
        
        # 投影到2D
        joints_2d = fisheye_project(joints_3d, camera_params)
        print(f"📐 Projected to 2D")
        
        # 统计有效投影点
        valid_mask = (joints_2d[:, 0] >= 0) & (joints_2d[:, 1] >= 0)
        print(f"  Valid projections: {valid_mask.sum()}/{len(joints_2d)}")
        
        # 绘制带骨架的图像
        img_with_skeleton = draw_skeleton_on_image(img_rgb, joints_2d, connections)
        
        # 创建3D可视化
        fig_3d = visualize_3d_skeleton(joints_3d, connections, joint_names,
                                       f"Sample #{idx}: 3D Skeleton")
        
        # 保存结果
        # 1. 并排显示：原图 + 带骨架的图
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        axes[0].imshow(img_rgb)
        axes[0].set_title(f"Sample #{idx}: Original Image\n{sample['img_path']}", fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(img_with_skeleton)
        axes[1].set_title(f"Sample #{idx}: 3D→2D Projection", fontsize=12)
        axes[1].axis('off')
        
        plt.tight_layout()
        output_2d = os.path.join(args.output_dir, f'sample_{idx:04d}_comparison.png')
        plt.savefig(output_2d, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"💾 Saved 2D comparison: {output_2d}")
        
        # 2. 保存3D可视化
        output_3d = os.path.join(args.output_dir, f'sample_{idx:04d}_3d_skeleton.png')
        fig_3d.savefig(output_3d, dpi=150, bbox_inches='tight')
        plt.close(fig_3d)
        print(f"💾 Saved 3D skeleton: {output_3d}")
        
        # 3. 打印关节坐标（前几个）
        print(f"\n📊 First 5 joints (3D coordinates):")
        for i in range(min(5, len(joints_3d))):
            print(f"  {i:2d} {joint_names[i]:15s}: "
                  f"[{joints_3d[i, 0]:7.3f}, {joints_3d[i, 1]:7.3f}, {joints_3d[i, 2]:7.3f}] → "
                  f"[{joints_2d[i, 0]:7.1f}, {joints_2d[i, 1]:7.1f}]")
    
    print(f"\n✅ Done! Results saved to: {args.output_dir}")
    print(f"\n💡 检查要点:")
    print(f"  1. 3D关节点坐标范围是否合理（通常在 -2 到 2 米之间）")
    print(f"  2. pelvis (joint 0) 是否接近坐标系原点")
    print(f"  3. 2D投影是否与图像中的人体对齐")
    print(f"  4. 骨架结构是否符合人体解剖学")


if __name__ == '__main__':
    main()
