#!/usr/bin/env python3
"""
交互式可视化 BEDLAM Dual-View 数据集中的 55 个关节骨架
支持 Mo2Cap2 (15关节) 和 Wholebody (55关节) 可视化
"""

import pickle
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import argparse
import os
from pathlib import Path



# === 新版 WHOLEBODY_JOINT_NAMES（严格对齐smplx.py前55个） ===
WHOLEBODY_JOINT_NAMES = [
    # 身体25个
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
    'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
    'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplx', 'right_eye_smplx',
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

# === 新版 WHOLEBODY_CONNECTIONS（身体+左手+右手，自动生成） ===
def make_chain_connections(chain):
    return [(chain[i], chain[i+1]) for i in range(len(chain)-1)]

# 身体主干（25个）
body_connections = []

# 左手（15个，起点为25）
left_hand_chains = [
    [20,25,26,27], # index
    [20,28,29,30], # middle
    [20,31,32,33], # pinky
    [20,34,35,36], # ring
    [20,37,38,39], # thumb
]
left_hand_connections = []
for chain in left_hand_chains:
    left_hand_connections += make_chain_connections(chain)

# 右手（15个，起点为40）
right_hand_chains = [
    [21,40,41,42], # index
    [21,43,44,45], # middle
    [21,46,47,48], # pinky
    [21,49,50,51], # ring
    [21,52,53,54], # thumb
]
right_hand_connections = []
for chain in right_hand_chains:
    right_hand_connections += make_chain_connections(chain)

WHOLEBODY_CONNECTIONS = body_connections + left_hand_connections + right_hand_connections

# === mo2cap2 names/connections严格对齐mo2cap2.py ===
MO2CAP2_JOINT_NAMES = [
    "neck",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_foot",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_foot",
]
MO2CAP2_CHAIN = [
    [0, 1, 2, 3],
    [0, 4, 5, 6],
    [1, 7, 8, 9, 10],
    [4, 11, 12, 13, 14],
    [7, 11]
]
MO2CAP2_CONNECTIONS = []
for chain in MO2CAP2_CHAIN:
    MO2CAP2_CONNECTIONS += make_chain_connections(chain)


def create_skeleton_trace(joints, connections, marker_size, color, name, joint_names=None):
    """
    创建骨架的 plotly trace
    
    Args:
        joints: (N, 3) 关节3D坐标
        connections: 骨架连接列表 [(start, end), ...]
        marker_size: 标记点大小
        color: 颜色
        name: 标记名称
        joint_names: 关节名称列表（用于悬停文本）
    
    Returns:
        (line_trace, marker_trace)
    """
    # 骨架线
    edges_x, edges_y, edges_z = [], [], []
    for start, end in connections:
        if start < len(joints) and end < len(joints):
            edges_x.extend([joints[start, 0], joints[end, 0], None])
            edges_y.extend([joints[start, 1], joints[end, 1], None])
            edges_z.extend([joints[start, 2], joints[end, 2], None])
    
    line_trace = go.Scatter3d(
        x=edges_x, y=edges_y, z=edges_z,
        mode='lines',
        line=dict(color=color, width=2),
        name=name,
        hoverinfo='skip',
        showlegend=False
    )
    
    # 关节点
    hover_text = []
    if joint_names:
        for i, pos in enumerate(joints):
            if i < len(joint_names):
                hover_text.append(f"{joint_names[i]}<br>({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
            else:
                hover_text.append(f"joint_{i}<br>({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
    else:
        for i, pos in enumerate(joints):
            hover_text.append(f"joint_{i}<br>({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
    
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


def visualize_single_frame(joints, joint_type='wholebody', output_file=None):
    """
    可视化单个帧的关节骨架
    
    Args:
        joints: (N, 3) 关节坐标
        joint_type: 'wholebody' 或 'mo2cap2'
        output_file: 输出HTML文件路径
    """
    fig = go.Figure()
    
    if joint_type == 'wholebody':
        connections = WHOLEBODY_CONNECTIONS
        joint_names = WHOLEBODY_JOINT_NAMES
        marker_size = 4  # 手部关节较多，缩小标记
    elif joint_type == 'mo2cap2':
        connections = MO2CAP2_CONNECTIONS
        joint_names = MO2CAP2_JOINT_NAMES
        marker_size = 6
    else:
        raise ValueError(f"Unknown joint type: {joint_type}")
    
    line_trace, marker_trace = create_skeleton_trace(
        joints, connections, marker_size=marker_size,
        color='blue', name='Skeleton', joint_names=joint_names
    )
    
    fig.add_trace(line_trace)
    fig.add_trace(marker_trace)
    
    # 设置坐标轴
    max_range = np.abs(joints).max() * 1.1
    if max_range < 0.1:
        max_range = 0.5
    
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=[-max_range, max_range]),
            yaxis=dict(range=[-max_range, max_range]),
            zaxis=dict(range=[-max_range, max_range]),
            aspectmode='cube'
        ),
        title=f'3D Skeleton Visualization ({joint_type})',
        hovermode='closest',
        width=900, height=900
    )
    
    if output_file:
        fig.write_html(output_file)
        print(f"✅ Saved to {output_file}")
    else:
        fig.show()
    
    return fig


def visualize_pkl_samples(pkl_file, num_samples=5, output_dir=None):
    """
    从PKL文件可视化多个样本
    
    Args:
        pkl_file: PKL文件路径
        num_samples: 可视化的样本数量
        output_dir: 输出目录
    """
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    # 兼容dict结构（如{'data_list': [...]})
    if isinstance(data, dict) and 'data_list' in data:
        data = data['data_list']
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📊 Loading from {pkl_file}")
    print(f"   Total frames: {len(data)}")
    
    # 随机采样
    indices = np.random.choice(len(data), min(num_samples, len(data)), replace=False)
    
    for idx, sample_idx in enumerate(indices):
        frame_data = data[sample_idx]
        frame_id = frame_data.get('frame_id', f'frame_{sample_idx}')
        
        print(f"\n📍 Sample {idx+1}: {frame_id}")
        
        # 可视化 Mo2Cap2 (15 关节)
        if 'mo2cap2_local_joints' in frame_data:
            joints_15 = frame_data['mo2cap2_local_joints']
            print(f"   ✓ Mo2Cap2 joints: {joints_15.shape}")
            
            if output_dir:
                output_file = output_dir / f'{frame_id}_mo2cap2_15joints.html'
                visualize_single_frame(joints_15, joint_type='mo2cap2', output_file=str(output_file))
            else:
                visualize_single_frame(joints_15, joint_type='mo2cap2')
        
        # 可视化 Wholebody (55 关节)
        if 'wholebody_local_joints' in frame_data:
            joints_55 = frame_data['wholebody_local_joints']
            print(f"   ✓ Wholebody joints: {joints_55.shape}")
            
            if output_dir:
                output_file = output_dir / f'{frame_id}_wholebody_55joints.html'
                visualize_single_frame(joints_55, joint_type='wholebody', output_file=str(output_file))
            else:
                visualize_single_frame(joints_55, joint_type='wholebody')


def create_comparison_figure(joints_15, joints_55, output_file=None):
    """
    创建 15 关节和 55 关节并排对比图
    """
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=('Mo2Cap2: 15 Joints', 'Wholebody: 55 Joints')
    )
    
    # Mo2Cap2
    line_15, marker_15 = create_skeleton_trace(
        joints_15, MO2CAP2_CONNECTIONS, marker_size=6,
        color='blue', name='Mo2Cap2', joint_names=MO2CAP2_JOINT_NAMES
    )
    
    # Wholebody
    line_55, marker_55 = create_skeleton_trace(
        joints_55, WHOLEBODY_CONNECTIONS, marker_size=4,
        color='red', name='Wholebody', joint_names=WHOLEBODY_JOINT_NAMES
    )
    
    fig.add_trace(line_15, row=1, col=1)
    fig.add_trace(marker_15, row=1, col=1)
    fig.add_trace(line_55, row=1, col=2)
    fig.add_trace(marker_55, row=1, col=2)
    
    # 设置坐标轴范围
    max_range = max(np.abs(joints_15).max(), np.abs(joints_55).max()) * 1.1
    if max_range < 0.1:
        max_range = 0.5
    
    for col in [1, 2]:
        fig.update_scenes(
            dict(
                xaxis=dict(range=[-max_range, max_range]),
                yaxis=dict(range=[-max_range, max_range]),
                zaxis=dict(range=[-max_range, max_range]),
                aspectmode='cube'
            ),
            row=1, col=col
        )
    
    fig.update_layout(
        title='Joint Representation Comparison',
        height=600, width=1400,
        hovermode='closest'
    )
    
    if output_file:
        fig.write_html(output_file)
        print(f"✅ Comparison saved to {output_file}")
    else:
        fig.show()
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='Visualize BEDLAM Dual-View PKL joints')
    parser.add_argument('--pkl', type=str, default='data/bedlam_dual/annotations/train.pkl',
                        help='Path to PKL file')
    parser.add_argument('--num-samples', type=int, default=3,
                        help='Number of samples to visualize')
    parser.add_argument('--output-dir', type=str, default='output/visualization',
                        help='Output directory for HTML files')
    parser.add_argument('--comparison', action='store_true',
                        help='Create comparison figure for 15 vs 55 joints')
    parser.add_argument('--check-both-splits', action='store_true',
                        help='Visualize both train.pkl and val.pkl')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🎨 BEDLAM Dual-View 55-Joint Interactive Visualization")
    print("=" * 60)
    
    if args.check_both_splits:
        # 检查train和val两个数据集
        for split in ['train', 'val']:
            pkl_path = f'data/bedlam_dual/annotations/{split}.pkl'
            if not os.path.exists(pkl_path):
                print(f"⚠️  {pkl_path} not found, skipping...")
                continue
            
            print(f"\n{'='*60}")
            print(f"📊 Checking {split}.pkl")
            print(f"{'='*60}")
            
            output_dir = Path(args.output_dir) / split
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 可视化几个样本
            visualize_pkl_samples(pkl_path, num_samples=args.num_samples, output_dir=str(output_dir))
        
        print(f"\n✅ Visualization complete! Check {args.output_dir}/")
        return
    
    if args.comparison:
        # 创建对比图
        with open(args.pkl, 'rb') as f:
            data = pickle.load(f)
        
        # 兼容dict结构
        if isinstance(data, dict) and 'data_list' in data:
            data = data['data_list']
        
        # 取第一个样本
        frame_data = data[0]
        if 'mo2cap2_local_joints' in frame_data and 'wholebody_local_joints' in frame_data:
            joints_15 = frame_data['mo2cap2_local_joints']
            joints_55 = frame_data['wholebody_local_joints']
            
            output_file = Path(args.output_dir) / 'comparison_15vs55_joints.html'
            output_file.parent.mkdir(parents=True, exist_ok=True)
            create_comparison_figure(joints_15, joints_55, str(output_file))
    else:
        # 可视化多个样本
        visualize_pkl_samples(args.pkl, num_samples=args.num_samples, output_dir=args.output_dir)
    
    print("\n✅ Visualization complete!")


if __name__ == '__main__':
    main()
