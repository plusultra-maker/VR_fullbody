"""
可交互3D可视化：可视化PKL文件中的Mo2Cap2 3D关节（支持html交互）

用法：
python scripts/dataset_preprocess/visualize_pkl_3d_joints_interactive.py \
    --pkl data/my_bedlam_ego/annotations/bedlam_train_fixed.pkl \
    --num_samples 5 \
    --output_dir visualizations/bedlam_aligned_interactive_fixed
"""
import os
import pickle
import argparse
import numpy as np
from pathlib import Path

# Plotly for interactive 3D
import plotly.graph_objects as go

def get_mo2cap2_skeleton():
    """Mo2Cap2骨架连接和关节名"""
    connections = [
        (0, 1), (0, 4),  # neck to shoulders
        (1, 2), (2, 3),  # right arm
        (4, 5), (5, 6),  # left arm
        (1, 7), (4, 11),  # shoulders to hips
        (7, 11),  # hip connection
        (7, 8), (8, 9), (9, 10),  # right leg
        (11, 12), (12, 13), (13, 14),  # left leg
    ]
    joint_names = [
        'neck', 'right_shoulder', 'right_elbow', 'right_wrist',
        'left_shoulder', 'left_elbow', 'left_wrist',
        'right_hip', 'right_knee', 'right_ankle', 'right_foot',
        'left_hip', 'left_knee', 'left_ankle', 'left_foot'
    ]
    return connections, joint_names


def visualize_mo2cap2_3d_interactive(joints_3d, connections, joint_names, title, output_html):
    """生成交互式3D骨架html"""
    edge_x, edge_y, edge_z = [], [], []
    for start_idx, end_idx in connections:
        edge_x.extend([joints_3d[start_idx, 0], joints_3d[end_idx, 0], None])
        edge_y.extend([joints_3d[start_idx, 1], joints_3d[end_idx, 1], None])
        edge_z.extend([joints_3d[start_idx, 2], joints_3d[end_idx, 2], None])
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='blue', width=4),
        hoverinfo='none',
        name='Skeleton')
    node_trace = go.Scatter3d(
        x=joints_3d[:, 0],
        y=joints_3d[:, 1],
        z=joints_3d[:, 2],
        mode='markers+text',
        marker=dict(size=8, color='red', line=dict(color='darkred', width=2)),
        text=[f"{i}:{name}" for i, name in enumerate(joint_names)],
        textposition="top center",
        textfont=dict(size=10),
        hovertemplate='<b>%{text}</b><br>X: %{x:.4f} m<br>Y: %{y:.4f} m<br>Z: %{z:.4f} m<br><extra></extra>',
        name='Joints')
    max_range = np.array([
        joints_3d[:, 0].max() - joints_3d[:, 0].min(),
        joints_3d[:, 1].max() - joints_3d[:, 1].min(),
        joints_3d[:, 2].max() - joints_3d[:, 2].min()
    ]).max() / 2.0
    max_range *= 1.5
    mid = joints_3d.mean(axis=0)
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        scene=dict(
            xaxis=dict(title='X (m)', range=[mid[0] - max_range, mid[0] + max_range]),
            yaxis=dict(title='Y (m)', range=[mid[1] - max_range, mid[1] + max_range]),
            zaxis=dict(title='Z (m)', range=[mid[2] - max_range, mid[2] + max_range]),
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        width=900, height=700, showlegend=True
    )
    fig.write_html(output_html)
    print(f"✅ 交互式3D骨架已保存: {output_html}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True, help='PKL文件路径')
    parser.add_argument('--num_samples', type=int, default=3, help='可视化样本数')
    parser.add_argument('--output_dir', default='visualizations/bedlam_aligned_interactive', help='输出目录')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    connections, joint_names = get_mo2cap2_skeleton()
    for i in range(min(args.num_samples, len(data_list))):
        joints = data_list[i]['mo2cap2_local_joints']
        title = f"Mo2Cap2 3D Skeleton (Sample {i})"
        output_html = os.path.join(args.output_dir, f"mo2cap2_3d_skeleton_{i}.html")
        visualize_mo2cap2_3d_interactive(joints, connections, joint_names, title, output_html)
    print(f"\n全部完成！在 {args.output_dir} 下查看html文件，浏览器打开可交互旋转观察。")

if __name__ == '__main__':
    main()
