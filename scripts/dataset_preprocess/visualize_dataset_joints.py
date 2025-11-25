#!/usr/bin/env python3
"""
可视化BEDLAM Dual-View数据集中的GT 3D Joints
支持多种joint类型：
- Mo2Cap2 (15关节)
- Wholebody (55关节)
- Body (25关节)
- Left/Right Hand Local (15关节, wrist-local)

用法:
    # 基本用法（不显示图片）
    python scripts/dataset_preprocess/visualize_dataset_joints.py \
        --pkl data/bedlam_dual/annotations_with_global/train.pkl \
        --num-samples 5 \
        --output-dir output/dataset_visualization
    
    # 显示图片（需要提供图片目录）
    python scripts/dataset_preprocess/visualize_dataset_joints.py \
        --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_with_global.pkl \
        --num-samples 5 \
        --output-dir output/dataset_visualization \
        --show-images \
        --pov-img-dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
        --third-img-dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd
"""

import argparse
import pickle
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from pathlib import Path
from PIL import Image
import random


# === Mo2Cap2 (15关节) 定义 ===
MO2CAP2_JOINT_NAMES = [
    "neck", "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_hip", "right_knee", "right_ankle", "right_foot",
    "left_hip", "left_knee", "left_ankle", "left_foot",
]
MO2CAP2_CHAINS = [
    [0, 1, 2, 3],      # neck -> right arm
    [0, 4, 5, 6],      # neck -> left arm
    [1, 7, 8, 9, 10],  # right shoulder -> right leg
    [4, 11, 12, 13, 14],  # left shoulder -> left leg
    [7, 11]            # hips connection
]

# === Body (25关节) 定义 ===
BODY_JOINT_NAMES = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
    'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
    'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 
    'left_eye_smplx', 'right_eye_smplx',
]
BODY_CHAINS = [
    [0, 1, 4, 7, 10],      # pelvis -> left leg
    [0, 2, 5, 8, 11],      # pelvis -> right leg
    [0, 3, 6, 9, 12, 15],  # pelvis -> spine -> head
    [12, 13, 16, 18, 20],  # neck -> left arm
    [12, 14, 17, 19, 21],  # neck -> right arm
]

# === Wholebody (55关节) 定义 ===
WHOLEBODY_JOINT_NAMES = BODY_JOINT_NAMES + [
    # 左手15
    'left_index1', 'left_index2', 'left_index3',
    'left_middle1', 'left_middle2', 'left_middle3',
    'left_pinky1', 'left_pinky2', 'left_pinky3',
    'left_ring1', 'left_ring2', 'left_ring3',
    'left_thumb1', 'left_thumb2', 'left_thumb3',
    # 右手15
    'right_index1', 'right_index2', 'right_index3',
    'right_middle1', 'right_middle2', 'right_middle3',
    'right_pinky1', 'right_pinky2', 'right_pinky3',
    'right_ring1', 'right_ring2', 'right_ring3',
    'right_thumb1', 'right_thumb2', 'right_thumb3',
]

# 手部连接
def make_chain_connections(chain):
    return [(chain[i], chain[i+1]) for i in range(len(chain)-1)]

# 左手（关节20是left_wrist，索引25-39是左手）
left_hand_chains = [
    [20, 25, 26, 27],  # index
    [20, 28, 29, 30],  # middle
    [20, 31, 32, 33],  # pinky
    [20, 34, 35, 36],  # ring
    [20, 37, 38, 39],  # thumb
]

# 右手（关节21是right_wrist，索引40-54是右手）
right_hand_chains = [
    [21, 40, 41, 42],  # index
    [21, 43, 44, 45],  # middle
    [21, 46, 47, 48],  # pinky
    [21, 49, 50, 51],  # ring
    [21, 52, 53, 54],  # thumb
]

WHOLEBODY_CHAINS = BODY_CHAINS + left_hand_chains + right_hand_chains

# === Hand Local Joints (15关节，wrist-local) 定义 ===
HAND_LOCAL_JOINT_NAMES = [
    'wrist',  # 原点
    'index1', 'index2', 'index3',
    'middle1', 'middle2', 'middle3',
    'pinky1', 'pinky2', 'pinky3',
    'ring1', 'ring2', 'ring3',
    'thumb1', 'thumb2', 'thumb3',
]

# 手部local chains（相对于wrist，索引0表示wrist在原点）
HAND_LOCAL_CHAINS = [
    [0, 1, 2, 3],      # wrist -> index
    [0, 4, 5, 6],      # wrist -> middle
    [0, 7, 8, 9],      # wrist -> pinky
    [0, 10, 11, 12],   # wrist -> ring
    [0, 13, 14, 15],   # wrist -> thumb
]


def get_connections_from_chains(chains):
    """从链式定义生成连接对"""
    connections = []
    for chain in chains:
        connections.extend(make_chain_connections(chain))
    return connections


def create_skeleton_trace(joints, connections, color, name, joint_names=None, marker_size=4):
    """创建骨架的plotly trace"""
    # 骨架线
    edges_x, edges_y, edges_z = [], [], []
    for start, end in connections:
        edges_x += [joints[start, 0], joints[end, 0], None]
        edges_y += [joints[start, 1], joints[end, 1], None]
        edges_z += [joints[start, 2], joints[end, 2], None]
    
    line_trace = go.Scatter3d(
        x=edges_x, y=edges_y, z=edges_z,
        mode='lines',
        line=dict(color=color, width=3),
        name=name + ' lines',
        hoverinfo='skip',
        showlegend=False
    )
    
    # 关节点
    hover_text = []
    if joint_names:
        for i, name_str in enumerate(joint_names):
            pos = joints[i]
            hover_text.append(f'{name_str}<br>({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})')
    else:
        for i in range(len(joints)):
            pos = joints[i]
            hover_text.append(f'Joint {i}<br>({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})')
    
    marker_trace = go.Scatter3d(
        x=joints[:, 0], y=joints[:, 1], z=joints[:, 2],
        mode='markers',
        marker=dict(size=marker_size, color=color),
        name=name,
        text=hover_text,
        hovertemplate='%{text}<extra></extra>',
        showlegend=True
    )
    
    return line_trace, marker_trace


def visualize_single_joint_type(joints, joint_type, title, output_file):
    """可视化单个joint类型"""
    # ensure numpy arrays
    joints = np.asarray(joints)

    if joint_type == 'mo2cap2':
        connections = get_connections_from_chains(MO2CAP2_CHAINS)
        joint_names = MO2CAP2_JOINT_NAMES
        marker_size = 6
        color = 'blue'
    elif joint_type == 'body':
        connections = get_connections_from_chains(BODY_CHAINS)
        joint_names = BODY_JOINT_NAMES
        marker_size = 5
        color = 'green'
    elif joint_type == 'wholebody':
        connections = get_connections_from_chains(WHOLEBODY_CHAINS)
        joint_names = WHOLEBODY_JOINT_NAMES
        marker_size = 4
        color = 'red'
    elif joint_type in ['left_hand_local', 'right_hand_local']:
        connections = get_connections_from_chains(HAND_LOCAL_CHAINS)
        joint_names = HAND_LOCAL_JOINT_NAMES
        marker_size = 5
        color = 'purple' if joint_type == 'left_hand_local' else 'orange'
    else:
        raise ValueError(f"Unknown joint type: {joint_type}")
    
    fig = go.Figure()
    
    # 添加骨架
    line_trace, marker_trace = create_skeleton_trace(
        joints, connections, color=color, name='GT',
        joint_names=joint_names, marker_size=marker_size
    )
    fig.add_trace(line_trace)
    fig.add_trace(marker_trace)
    
    # 设置坐标轴范围
    max_range = np.abs(joints).max() * 1.1
    if max_range < 0.1:
        max_range = 1.0
    
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=[-max_range, max_range], title='X'),
            yaxis=dict(range=[-max_range, max_range], title='Y'),
            zaxis=dict(range=[-max_range, max_range], title='Z'),
            aspectmode='cube'
        ),
        title=title,
        height=700, width=900,
        hovermode='closest'
    )
    
    fig.write_html(output_file)
    print(f"  ✅ Saved: {output_file}")
    
    return fig


def visualize_all_joint_types(sample_data, output_prefix):
    """可视化所有可用的joint类型"""
    print(f"\n🎨 Visualizing sample: {output_prefix}")
    
    # Mo2Cap2 joints (15)
    if 'mo2cap2_local_joints' in sample_data:
        joints = sample_data['mo2cap2_local_joints']
        visualize_single_joint_type(
            joints, 'mo2cap2',
            f'Mo2Cap2 Joints (15)',
            f"{output_prefix}_mo2cap2.html"
        )
    
    # Body joints (25)
    if 'smplx_body_joints' in sample_data:
        joints = sample_data['smplx_body_joints']
        visualize_single_joint_type(
            joints, 'body',
            f'Body Joints (25)',
            f"{output_prefix}_body.html"
        )
    
    # Wholebody joints (55)
    if 'wholebody_local_joints' in sample_data:
        joints = sample_data['wholebody_local_joints']
        visualize_single_joint_type(
            joints, 'wholebody',
            f'Wholebody Joints (55)',
            f"{output_prefix}_wholebody.html"
        )
    
    # Left hand local joints (15)
    if 'left_hand_local_joints' in sample_data:
        joints = sample_data['left_hand_local_joints']
        # 添加wrist原点(0,0,0)
        joints_with_wrist = np.vstack([[0, 0, 0], joints])
        visualize_single_joint_type(
            joints_with_wrist, 'left_hand_local',
            f'Left Hand Local Joints (15+wrist)',
            f"{output_prefix}_left_hand.html"
        )
    
    # Right hand local joints (15)
    if 'right_hand_local_joints' in sample_data:
        joints = sample_data['right_hand_local_joints']
        # 添加wrist原点(0,0,0)
        joints_with_wrist = np.vstack([[0, 0, 0], joints])
        visualize_single_joint_type(
            joints_with_wrist, 'right_hand_local',
            f'Right Hand Local Joints (15+wrist)',
            f"{output_prefix}_right_hand.html"
        )


def visualize_comparison(sample_data, output_file):
    """创建多种joint类型的对比可视化"""
    available_types = []
    joints_dict = {}
    
    # 检查可用的joint类型
    if 'mo2cap2_local_joints' in sample_data:
        available_types.append('mo2cap2')
        joints_dict['mo2cap2'] = sample_data['mo2cap2_local_joints']
    
    if 'smplx_body_joints' in sample_data:
        available_types.append('body')
        joints_dict['body'] = sample_data['smplx_body_joints']
    
    if 'wholebody_local_joints' in sample_data:
        available_types.append('wholebody')
        joints_dict['wholebody'] = sample_data['wholebody_local_joints']
    
    if len(available_types) == 0:
        print("  ⚠️  No joints available for comparison")
        return
    
    # 创建subplot
    n_types = len(available_types)
    fig = make_subplots(
        rows=1, cols=n_types,
        specs=[[{'type': 'scatter3d'} for _ in range(n_types)]],
        subplot_titles=[f'{t.upper()} ({len(joints_dict[t])} joints)' for t in available_types]
    )
    
    # 添加每种joint类型
    for col_idx, joint_type in enumerate(available_types, start=1):
        joints = joints_dict[joint_type]
        
        if joint_type == 'mo2cap2':
            connections = get_connections_from_chains(MO2CAP2_CHAINS)
            joint_names = MO2CAP2_JOINT_NAMES
            marker_size = 6
            color = 'blue'
        elif joint_type == 'body':
            connections = get_connections_from_chains(BODY_CHAINS)
            joint_names = BODY_JOINT_NAMES
            marker_size = 5
            color = 'green'
        elif joint_type == 'wholebody':
            connections = get_connections_from_chains(WHOLEBODY_CHAINS)
            joint_names = WHOLEBODY_JOINT_NAMES
            marker_size = 4
            color = 'red'
        
        line_trace, marker_trace = create_skeleton_trace(
            joints, connections, color=color, name=joint_type,
            joint_names=joint_names, marker_size=marker_size
        )
        
        fig.add_trace(line_trace, row=1, col=col_idx)
        fig.add_trace(marker_trace, row=1, col=col_idx)
    
    # 设置坐标轴范围（所有subplot使用相同范围）
    all_joints = np.concatenate([joints_dict[t] for t in available_types], axis=0)
    max_range = np.abs(all_joints).max() * 1.1
    if max_range < 0.1:
        max_range = 1.0
    
    for col in range(1, n_types + 1):
        fig.update_scenes(
            xaxis=dict(range=[-max_range, max_range]),
            yaxis=dict(range=[-max_range, max_range]),
            zaxis=dict(range=[-max_range, max_range]),
            aspectmode='cube',
            row=1, col=col
        )
    
    fig.update_layout(
        title='Joint Types Comparison',
        height=700, width=500 * n_types,
        hovermode='closest'
    )
    
    fig.write_html(output_file)
    print(f"  ✅ Saved comparison: {output_file}")


def visualize_images(sample_data, output_file, pov_img_dir=None, third_img_dir=None):
    """显示POV和第三人称视角图片
    
    Args:
        sample_data: 样本数据
        output_file: 输出文件路径
        pov_img_dir: POV图片目录（如果None则使用PKL中的完整路径）
        third_img_dir: 第三人称图片目录（如果None则使用PKL中的完整路径）
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # POV图片
    pov_filename = sample_data.get('pov_image_file', sample_data.get('pov_img_path', ''))
    if pov_img_dir is not None:
        # 如果提供了目录，拼接完整路径
        pov_path = os.path.join(pov_img_dir, os.path.basename(pov_filename))
    else:
        # 否则使用PKL中的路径
        pov_path = pov_filename
    
    if pov_path and os.path.exists(pov_path):
        pov_img = Image.open(pov_path)
        axes[0].imshow(pov_img)
        axes[0].set_title(f'POV View\n{os.path.basename(pov_path)}')
        axes[0].axis('off')
    else:
        axes[0].text(0.5, 0.5, f'POV image not found\n{pov_path}', ha='center', va='center')
        axes[0].set_title('POV View')
        axes[0].axis('off')
    
    # 第三人称图片
    third_filename = sample_data.get('third_image_file', sample_data.get('3rd_img_path', ''))
    if third_img_dir is not None:
        # 如果提供了目录，拼接完整路径
        third_path = os.path.join(third_img_dir, os.path.basename(third_filename))
    else:
        # 否则使用PKL中的路径
        third_path = third_filename
    
    if third_path and os.path.exists(third_path):
        third_img = Image.open(third_path)
        axes[1].imshow(third_img)
        axes[1].set_title(f'3rd Person View\n{os.path.basename(third_path)}')
        axes[1].axis('off')
    else:
        axes[1].text(0.5, 0.5, f'3rd view image not found\n{third_path}', ha='center', va='center')
        axes[1].set_title('3rd Person View')
        axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✅ Saved images: {output_file}")


def print_sample_info(sample_data, sample_idx):
    """打印样本信息"""
    print(f"\n📋 Sample #{sample_idx} Info:")
    
    # 图片路径
    pov_path = sample_data.get('pov_image_file', sample_data.get('pov_img_path', 'N/A'))
    third_path = sample_data.get('third_image_file', sample_data.get('3rd_img_path', 'N/A'))
    print(f"   POV image: {pov_path}")
    print(f"   3rd image: {third_path}")
    
    # Joint数据
    print(f"\n   Available joints:")
    if 'mo2cap2_local_joints' in sample_data:
        joints = sample_data['mo2cap2_local_joints']
        print(f"   ✓ mo2cap2_local_joints: {joints.shape}")
    
    if 'smplx_body_joints' in sample_data:
        joints = sample_data['smplx_body_joints']
        print(f"   ✓ smplx_body_joints: {joints.shape}")
    
    if 'wholebody_local_joints' in sample_data:
        joints = sample_data['wholebody_local_joints']
        print(f"   ✓ wholebody_local_joints: {joints.shape}")
    
    if 'left_hand_local_joints' in sample_data:
        joints = sample_data['left_hand_local_joints']
        print(f"   ✓ left_hand_local_joints: {joints.shape}")
    
    if 'right_hand_local_joints' in sample_data:
        joints = sample_data['right_hand_local_joints']
        print(f"   ✓ right_hand_local_joints: {joints.shape}")
    
    # SMPLX参数
    if 'smplx_params' in sample_data:
        smplx = sample_data['smplx_params']
        print(f"\n   SMPLX parameters:")
        for key, value in smplx.items():
            if hasattr(value, 'shape'):
                print(f"   ✓ {key}: {value.shape}")


def main():
    parser = argparse.ArgumentParser(description='Visualize BEDLAM Dual-View Dataset GT Joints')
    parser.add_argument('--pkl', type=str, 
                        default='data/bedlam_dual/annotations_with_global/train.pkl',
                        help='Path to dataset PKL file')
    parser.add_argument('--output-dir', type=str, 
                        default='output/dataset_visualization',
                        help='Output directory for visualizations')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Number of samples to visualize')
    parser.add_argument('--indices', type=int, nargs='+', default=None,
                        help='Specific sample indices to visualize (e.g., --indices 0 10 20)')
    parser.add_argument('--show-images', action='store_true',
                        help='Also save input images')
    parser.add_argument('--pov-img-dir', type=str, default=None,
                        help='Directory containing POV images (default: use paths in PKL)')
    parser.add_argument('--third-img-dir', type=str, default=None,
                        help='Directory containing 3rd person view images (default: use paths in PKL)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("🎨 BEDLAM Dual-View Dataset GT Joints Visualization")
    print("=" * 80)
    
    # 读取数据
    print(f"\n📂 Loading dataset from: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    
    # 处理dict格式 {'data_list': [...]}
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    else:
        data_list = data
    
    print(f"   Total samples: {len(data_list)}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 确定要可视化的样本
    if args.indices is not None:
        selected_indices = args.indices
        print(f"   Visualizing specific indices: {selected_indices}")
    else:
        # 随机采样
        num_samples = min(args.num_samples, len(data_list))
        selected_indices = random.sample(range(len(data_list)), num_samples)
        print(f"   Randomly selected {num_samples} samples")
    
    # 可视化每个样本
    for idx in selected_indices:
        sample_data = data_list[idx]
        
        # 打印样本信息
        print_sample_info(sample_data, idx)
        
        # 输出文件前缀
        output_prefix = os.path.join(args.output_dir, f'sample_{idx:04d}')
        
        # 可视化所有joint类型（单独）
        visualize_all_joint_types(sample_data, output_prefix)
        
        # 创建对比图
        visualize_comparison(sample_data, f"{output_prefix}_comparison.html")
        
        # 可视化图片（如果需要）
        if args.show_images:
            visualize_images(sample_data, f"{output_prefix}_images.png", 
                           pov_img_dir=args.pov_img_dir, 
                           third_img_dir=args.third_img_dir)
    
    print("\n" + "=" * 80)
    print(f"✅ Visualization complete! Check {args.output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
