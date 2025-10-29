"""
检查PKL文件中的3D关节点数据

功能：
1. 从pkl文件中加载样本
2. 打印3D关节点坐标
3. 将3D关节点投影到2D图像上
4. 可视化对比（3D pose + 图像投影）

用法：
python scripts/visualization_script/visualize_pkl_3d_joints.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --img_prefix /path/to/images \
    --num_samples 5 \
    --output_dir visualizations/pkl_check
"""

import argparse
import pickle
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_pkl(pkl_path):
    """加载PKL文件"""
    print(f"📂 Loading PKL from: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    elif isinstance(data, list):
        data_list = data
    else:
        raise ValueError(f"Unknown PKL format. Keys: {data.keys() if isinstance(data, dict) else 'Not a dict'}")
    
    print(f"✅ Loaded {len(data_list)} samples")
    return data_list


def print_sample_info(sample, idx):
    """打印样本详细信息"""
    print("\n" + "="*80)
    print(f"Sample #{idx}")
    print("="*80)
    
    print(f"📷 Image Path: {sample.get('img_path', 'N/A')}")
    
    # 检查可用的关节点
    joint_keys = [k for k in sample.keys() if 'joint' in k.lower()]
    print(f"\n🦴 Available joint keys: {joint_keys}")
    
    # 打印每种关节点的信息
    for key in joint_keys:
        joints = sample[key]
        if isinstance(joints, np.ndarray):
            print(f"\n  {key}:")
            print(f"    Shape: {joints.shape}")
            print(f"    Data type: {joints.dtype}")
            print(f"    Min: {joints.min():.4f}, Max: {joints.max():.4f}")
            print(f"    Mean: {joints.mean():.4f}, Std: {joints.std():.4f}")
            print(f"\n    First 5 joints (x, y, z):")
            for i in range(min(5, len(joints))):
                print(f"      Joint {i:2d}: [{joints[i, 0]:8.4f}, {joints[i, 1]:8.4f}, {joints[i, 2]:8.4f}]")
    
    # 检查SMPLX参数
    if 'smplx_params' in sample:
        smplx = sample['smplx_params']
        print(f"\n🎭 SMPLX Parameters:")
        for key, val in smplx.items():
            if isinstance(val, np.ndarray):
                print(f"    {key}: shape={val.shape}, dtype={val.dtype}")
            else:
                print(f"    {key}: {val}")
    
    # 检查其他字段
    other_keys = [k for k in sample.keys() if k not in joint_keys and k != 'smplx_params' and k not in ['img_path', 'depth_path', 'seg_path']]
    if other_keys:
        print(f"\n📋 Other fields: {other_keys}")


def visualize_3d_joints(joints, title="3D Joints", joint_connections=None):
    """可视化3D关节点"""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制关节点
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], 
               c='red', marker='o', s=50, alpha=0.8)
    
    # 标注关节点编号
    for i in range(len(joints)):
        ax.text(joints[i, 0], joints[i, 1], joints[i, 2], 
                str(i), fontsize=8)
    
    # 如果提供了连接关系，绘制骨架
    if joint_connections is not None:
        for connection in joint_connections:
            start_idx, end_idx = connection
            if start_idx < len(joints) and end_idx < len(joints):
                xs = [joints[start_idx, 0], joints[end_idx, 0]]
                ys = [joints[start_idx, 1], joints[end_idx, 1]]
                zs = [joints[start_idx, 2], joints[end_idx, 2]]
                ax.plot(xs, ys, zs, 'b-', linewidth=2, alpha=0.6)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    
    # 设置相同的坐标轴范围
    max_range = np.array([
        joints[:, 0].max() - joints[:, 0].min(),
        joints[:, 1].max() - joints[:, 1].min(),
        joints[:, 2].max() - joints[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (joints[:, 0].max() + joints[:, 0].min()) * 0.5
    mid_y = (joints[:, 1].max() + joints[:, 1].min()) * 0.5
    mid_z = (joints[:, 2].max() + joints[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    return fig


def project_3d_to_2d_fisheye(joints_3d, camera_params):
    """
    将3D关节点投影到鱼眼相机的2D图像上
    
    简化版投影（如果没有相机参数，使用简单的透视投影）
    """
    # TODO: 实现真实的鱼眼投影
    # 暂时使用简单透视投影
    if joints_3d.shape[1] == 3:
        # 假设相机在原点，Z轴向前
        # 简单投影: x' = fx * X/Z, y' = fy * Y/Z
        fx, fy = 500, 500  # 假设焦距
        cx, cy = 512, 512  # 假设图像中心
        
        joints_2d = np.zeros((len(joints_3d), 2))
        for i, joint in enumerate(joints_3d):
            if joint[2] > 0:  # Z > 0 才投影
                joints_2d[i, 0] = fx * joint[0] / joint[2] + cx
                joints_2d[i, 1] = fy * joint[1] / joint[2] + cy
            else:
                joints_2d[i] = [-1, -1]  # 标记为无效
        
        return joints_2d
    return None


def visualize_on_image(img_path, joints_2d, output_path=None):
    """在图像上绘制2D关节点"""
    if not os.path.exists(img_path):
        print(f"⚠️  Image not found: {img_path}")
        return None
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️  Failed to load image: {img_path}")
        return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 绘制关节点
    for i, (x, y) in enumerate(joints_2d):
        if x >= 0 and y >= 0 and x < img.shape[1] and y < img.shape[0]:
            cv2.circle(img, (int(x), int(y)), 5, (255, 0, 0), -1)
            cv2.putText(img, str(i), (int(x)+5, int(y)+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    if output_path:
        plt.figure(figsize=(12, 12))
        plt.imshow(img)
        plt.title(f"2D Projection on Image\n{os.path.basename(img_path)}")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  💾 Saved: {output_path}")
    
    return img


def get_mo2cap2_skeleton():
    """Mo2Cap2 15关节的骨架连接"""
    # Mo2Cap2关节顺序（基于EgoBody）
    # 0: pelvis, 1: left_hip, 2: right_hip, 3: spine1, 4: left_knee,
    # 5: right_knee, 6: spine2, 7: left_ankle, 8: right_ankle, 9: spine3,
    # 10: left_foot, 11: right_foot, 12: neck, 13: left_collar, 14: right_collar
    connections = [
        (0, 1), (0, 2), (0, 3),  # pelvis to hips and spine
        (1, 4), (2, 5),  # hips to knees
        (3, 6), (6, 9),  # spine chain
        (4, 7), (5, 8),  # knees to ankles
        (7, 10), (8, 11),  # ankles to feet
        (9, 12),  # spine to neck
        (12, 13), (12, 14),  # neck to collars
    ]
    return connections


def main():
    parser = argparse.ArgumentParser(description='Visualize 3D joints from PKL file')
    parser.add_argument('--pkl', type=str, required=True,
                       help='Path to PKL annotation file')
    parser.add_argument('--img_prefix', type=str, default='',
                       help='Image root directory')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to visualize')
    parser.add_argument('--sample_indices', type=int, nargs='+', default=None,
                       help='Specific sample indices to visualize (e.g., 0 10 20)')
    parser.add_argument('--output_dir', type=str, default='visualizations/pkl_check',
                       help='Output directory for visualizations')
    parser.add_argument('--joint_type', type=str, default='mo2cap2_local_joints',
                       choices=['mo2cap2_local_joints', 'renderpeople_local_joints'],
                       help='Type of joints to visualize')
    parser.add_argument('--print_only', action='store_true',
                       help='Only print joint coordinates without visualization')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载PKL
    data_list = load_pkl(args.pkl)
    
    # 确定要检查的样本
    if args.sample_indices:
        indices = args.sample_indices
    else:
        # 均匀采样
        if args.num_samples >= len(data_list):
            indices = list(range(len(data_list)))
        else:
            step = len(data_list) // args.num_samples
            indices = [i * step for i in range(args.num_samples)]
    
    print(f"\n🔍 Checking {len(indices)} samples: {indices}")
    
    # Mo2Cap2骨架连接
    skeleton_connections = get_mo2cap2_skeleton()
    
    # 处理每个样本
    for idx in indices:
        if idx >= len(data_list):
            print(f"⚠️  Sample index {idx} out of range (max: {len(data_list)-1})")
            continue
        
        sample = data_list[idx]
        
        # 打印详细信息
        print_sample_info(sample, idx)
        
        if args.print_only:
            continue
        
        # 获取3D关节点
        if args.joint_type not in sample:
            print(f"⚠️  '{args.joint_type}' not found in sample {idx}")
            continue
        
        joints_3d = sample[args.joint_type]
        
        # 可视化3D关节点
        fig = visualize_3d_joints(
            joints_3d,
            title=f"Sample #{idx}: {args.joint_type}",
            joint_connections=skeleton_connections if 'mo2cap2' in args.joint_type else None
        )
        output_3d_path = os.path.join(args.output_dir, f'sample_{idx:04d}_3d.png')
        fig.savefig(output_3d_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  💾 Saved 3D visualization: {output_3d_path}")
        
        # 如果有图像路径，尝试投影到2D
        if 'img_path' in sample and args.img_prefix:
            img_full_path = os.path.join(args.img_prefix, sample['img_path'])
            
            # 简单投影（需要改进为真实鱼眼投影）
            joints_2d = project_3d_to_2d_fisheye(joints_3d, None)
            
            if joints_2d is not None:
                output_2d_path = os.path.join(args.output_dir, f'sample_{idx:04d}_2d.png')
                visualize_on_image(img_full_path, joints_2d, output_2d_path)
        
        print()  # 空行分隔
    
    print(f"\n✅ Done! Visualizations saved to: {args.output_dir}")
    print(f"\n💡 Tips:")
    print(f"  - Check if joint coordinates are in reasonable range (e.g., -2 to 2 meters)")
    print(f"  - Verify that pelvis (joint 0) is near origin")
    print(f"  - Compare 3D structure with expected human skeleton")
    print(f"  - Check if 2D projections align with actual body in image (if available)")


if __name__ == '__main__':
    main()
