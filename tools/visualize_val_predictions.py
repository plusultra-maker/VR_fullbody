#!/usr/bin/env python3
"""
可视化验证集预测结果
- 显示POV和第三人称原始图片
- 交互式HTML 3D骨架可视化（GT vs 预测）
- 保存SMPLX参数为npz格式

用法:
    python tools/visualize_val_predictions.py --pkl ./visualizations/val_predictions/val_predictions.pkl
"""

import pickle
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import argparse
import os
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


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
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplx', 'right_eye_smplx',
]

# Body主链
BODY_CHAINS = [
    [0, 1, 4, 7, 10],  # pelvis -> left leg
    [0, 2, 5, 8, 11],     # pelvis -> right leg
    [0, 3, 6, 9, 12, 15], # pelvis -> spine -> head
    [12, 13, 16, 18, 20], # neck -> left arm
    [12, 14, 17, 19, 21], # neck -> right arm
]

# === Wholebody (55关节) 定义 ===
# = Body(25) + Left Hand(15) + Right Hand(15)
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
    'index1', 'index2', 'index3',
    'middle1', 'middle2', 'middle3',
    'pinky1', 'pinky2', 'pinky3',
    'ring1', 'ring2', 'ring3',
    'thumb1', 'thumb2', 'thumb3',
]

# 手部local chains（相对于wrist，索引0表示wrist在原点）
HAND_LOCAL_CHAINS = [
    [0, 1, 2],    # index
    [3, 4, 5],    # middle
    [6, 7, 8],    # pinky
    [9, 10, 11],  # ring
    [12, 13, 14], # thumb
]


def get_connections_from_chains(chains):
    """从链式定义生成连接对"""
    connections = []
    for chain in chains:
        connections += make_chain_connections(chain)
    return connections


def create_skeleton_trace(joints, connections, color, name, joint_names=None, marker_size=4):
    """创建骨架的plotly trace
    
    Note: SMPLX coordinate system uses X-right, Y-up, Z-forward.
    To display correctly from viewer's perspective, we flip X axis.
    """
    # ⭐ Flip X axis to correct left-right orientation
    joints = joints.copy()
    joints[:, 0] = -joints[:, 0]
    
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
        line=dict(color=color, width=3),
        name=name + ' lines',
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


def visualize_comparison(gt_joints, pred_joints, joint_type, title, output_file):
    """创建GT vs 预测的对比可视化"""
    # ensure numpy arrays
    gt_joints = np.asarray(gt_joints)
    pred_joints = np.asarray(pred_joints)

    if joint_type == 'mo2cap2':
        connections = get_connections_from_chains(MO2CAP2_CHAINS)
        joint_names = MO2CAP2_JOINT_NAMES
        marker_size = 6
    elif joint_type == 'body':
        # ⭐ Body-only: 25 joints
        connections = get_connections_from_chains(BODY_CHAINS)
        joint_names = BODY_JOINT_NAMES
        marker_size = 5
    elif joint_type == 'wholebody':
        connections = get_connections_from_chains(WHOLEBODY_CHAINS)
        joint_names = WHOLEBODY_JOINT_NAMES
        marker_size = 4
    elif joint_type in ['left_hand_local', 'right_hand_local']:
        # Many hand-local arrays contain only the 15 finger joints (wrist not included).
        # For clearer visualization we add an explicit wrist joint at the origin (0,0,0)
        # and draw chains from wrist -> each finger's first joint, then along the finger.

        def _add_wrist(joints):
            j = np.asarray(joints)
            if j.ndim != 2 or j.shape[1] != 3:
                return j
            # If wrist already present (16 joints), assume index 0 is wrist
            if j.shape[0] == 16:
                return j
            # If only 15 joints (finger joints), prepend wrist at origin
            if j.shape[0] == 15:
                wrist = np.zeros((1, 3), dtype=j.dtype)
                return np.vstack([wrist, j])
            # otherwise, return as-is (best-effort)
            return j

        gt_joints = _add_wrist(gt_joints)
        pred_joints = _add_wrist(pred_joints)

        # Define chains that include wrist (index 0) connecting to each finger's base joint
        HAND_LOCAL_CHAINS_WITH_WRIST = [
            [0, 1, 2, 3],    # index: wrist -> index1..3
            [0, 4, 5, 6],    # middle
            [0, 7, 8, 9],    # pinky
            [0, 10, 11, 12], # ring
            [0, 13, 14, 15], # thumb
        ]

        connections = get_connections_from_chains(HAND_LOCAL_CHAINS_WITH_WRIST)
        joint_names = ['wrist'] + HAND_LOCAL_JOINT_NAMES
        marker_size = 6
    else:
        raise ValueError(f"Unknown joint type: {joint_type}")
    
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=('Ground Truth', 'Prediction')
    )
    
    # GT
    gt_line, gt_marker = create_skeleton_trace(
        gt_joints, connections, color='blue', name='GT',
        joint_names=joint_names, marker_size=marker_size
    )
    fig.add_trace(gt_line, row=1, col=1)
    fig.add_trace(gt_marker, row=1, col=1)
    
    # Prediction
    pred_line, pred_marker = create_skeleton_trace(
        pred_joints, connections, color='red', name='Pred',
        joint_names=joint_names, marker_size=marker_size
    )
    fig.add_trace(pred_line, row=1, col=2)
    fig.add_trace(pred_marker, row=1, col=2)
    
    # 计算误差
    # ensure shapes match for error computation (fallback: compute for min length)
    try:
        min_len = min(pred_joints.shape[0], gt_joints.shape[0])
        error = np.sqrt(np.sum((pred_joints[:min_len] - gt_joints[:min_len])**2, axis=-1))
    except Exception:
        # if something unexpected, fall back to zeros
        error = np.zeros((1,), dtype=float)
    mean_error = error.mean()
    max_error = error.max()
    
    # 设置坐标轴范围
    all_joints = np.concatenate([gt_joints, pred_joints], axis=0)
    max_range = np.abs(all_joints).max() * 1.1
    if max_range < 0.1:
        max_range = 0.5
    
    for col in [1, 2]:
        fig.update_scenes(
            dict(
                xaxis=dict(range=[-max_range, max_range], title='X (Left-Right, flipped for view)'),
                yaxis=dict(range=[-max_range, max_range], title='Y (Up-Down)'),
                zaxis=dict(range=[-max_range, max_range], title='Z (Front-Back)'),
                aspectmode='cube'
            ),
            row=1, col=col
        )
    
    fig.update_layout(
        title=f'{title}<br>MPJPE: {mean_error:.4f} mm (max: {max_error:.4f} mm)',
        height=700, width=1400,
        hovermode='closest'
    )
    
    fig.write_html(output_file)
    print(f"  ✅ Saved 3D visualization: {output_file}")
    
    return mean_error, max_error


def visualize_images(pov_image_path, third_image_path, output_file):
    """显示并保存POV和第三人称视角图片"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # POV图片
    if os.path.exists(pov_image_path):
        pov_img = Image.open(pov_image_path)
        axes[0].imshow(pov_img)
        axes[0].set_title('POV (First-Person View)', fontsize=14)
        axes[0].axis('off')
    else:
        axes[0].text(0.5, 0.5, 'POV Image Not Found', 
                    ha='center', va='center', fontsize=14)
        axes[0].axis('off')
    
    # 第三人称图片
    if os.path.exists(third_image_path):
        third_img = Image.open(third_image_path)
        axes[1].imshow(third_img)
        axes[1].set_title('Third-Person View', fontsize=14)
        axes[1].axis('off')
    else:
        axes[1].text(0.5, 0.5, 'Third-Person Image Not Found',
                    ha='center', va='center', fontsize=14)
        axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✅ Saved images: {output_file}")


def save_smplx_params(smplx_params, output_file):
    """保存SMPLX参数为npz格式"""
    # 确保所有参数都是numpy数组
    params_to_save = {}
    for key, value in smplx_params.items():
        if hasattr(value, 'cpu'):  # torch tensor
            params_to_save[key] = value.cpu().numpy()
        elif isinstance(value, np.ndarray):
            params_to_save[key] = value
        else:
            params_to_save[key] = np.array(value)
    
    np.savez(output_file, **params_to_save)
    print(f"  ✅ Saved SMPLX params: {output_file}")


def stitch_wholebody_joints(body_joints, left_hand_joints, right_hand_joints):
    """
    拼接body和hand joints为完整的wholebody (55 joints)
    
    Args:
        body_joints: (25, 3) - pelvis-centered body joints
        left_hand_joints: (15, 3) - wrist-local left hand joints
        right_hand_joints: (15, 3) - wrist-local right hand joints
    
    Returns:
        wholebody_joints: (55, 3) - Body(25) + Left Hand(15) + Right Hand(15)
    """
    body_joints = np.asarray(body_joints)
    left_hand_joints = np.asarray(left_hand_joints)
    right_hand_joints = np.asarray(right_hand_joints)
    
    # 获取wrist的全局位置
    left_wrist_global = body_joints[20:21, :]  # (1, 3)
    right_wrist_global = body_joints[21:22, :]  # (1, 3)
    
    # 将hand joints从wrist-local转换为global（pelvis-centered）
    left_hand_global = left_hand_joints + left_wrist_global  # (15, 3)
    right_hand_global = right_hand_joints + right_wrist_global  # (15, 3)
    
    # 拼接: Body(25) + Left Hand(15) + Right Hand(15) = 55
    wholebody = np.concatenate([
        body_joints,         # 0-24
        left_hand_global,    # 25-39
        right_hand_global    # 40-54
    ], axis=0)
    
    return wholebody


def generate_index_html(samples_info, output_dir):
    """
    生成index.html汇总页面
    
    Args:
        samples_info: List of dicts containing sample information
        output_dir: Output directory path
    """
    html_lines = []
    html_lines.append("<!DOCTYPE html>")
    html_lines.append("<html>")
    html_lines.append("<head>")
    html_lines.append("    <meta charset='UTF-8'>")
    html_lines.append("    <title>Validation Predictions Visualization</title>")
    html_lines.append("    <style>")
    html_lines.append("        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }")
    html_lines.append("        h1 { color: #333; text-align: center; }")
    html_lines.append("        .summary { background: white; padding: 20px; margin: 20px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }")
    html_lines.append("        table { width: 100%; border-collapse: collapse; background: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }")
    html_lines.append("        th { background: #4CAF50; color: white; padding: 12px; text-align: left; }")
    html_lines.append("        td { padding: 10px; border-bottom: 1px solid #ddd; }")
    html_lines.append("        tr:hover { background: #f5f5f5; }")
    html_lines.append("        .img-preview { max-width: 400px; height: auto; border-radius: 4px; }")
    html_lines.append("        .links a { display: inline-block; margin: 2px 5px; padding: 5px 10px; background: #2196F3; color: white; text-decoration: none; border-radius: 4px; font-size: 12px; }")
    html_lines.append("        .links a:hover { background: #0b7dda; }")
    html_lines.append("        .error-val { color: #f44336; font-weight: bold; }")
    html_lines.append("        .error-low { color: #4CAF50; }")
    html_lines.append("        .error-mid { color: #FF9800; }")
    html_lines.append("        .error-high { color: #f44336; }")
    html_lines.append("    </style>")
    html_lines.append("</head>")
    html_lines.append("<body>")
    html_lines.append("    <h1>🎨 Validation Predictions Visualization</h1>")
    
    # Summary statistics
    html_lines.append("    <div class='summary'>")
    html_lines.append(f"        <h2>📊 Summary</h2>")
    html_lines.append(f"        <p><strong>Total Samples:</strong> {len(samples_info)}</p>")
    
    # Calculate average errors
    body_errors = [s['body_mpjpe'] for s in samples_info if 'body_mpjpe' in s and s['body_mpjpe'] is not None]
    lhand_errors = [s['left_hand_mpjpe'] for s in samples_info if 'left_hand_mpjpe' in s and s['left_hand_mpjpe'] is not None]
    rhand_errors = [s['right_hand_mpjpe'] for s in samples_info if 'right_hand_mpjpe' in s and s['right_hand_mpjpe'] is not None]
    wholebody_errors = [s['wholebody_mpjpe'] for s in samples_info if 'wholebody_mpjpe' in s and s['wholebody_mpjpe'] is not None]
    
    if body_errors:
        html_lines.append(f"        <p><strong>Body MPJPE:</strong> {np.mean(body_errors):.4f} ± {np.std(body_errors):.4f} mm</p>")
    if lhand_errors:
        html_lines.append(f"        <p><strong>Left Hand MPJPE:</strong> {np.mean(lhand_errors):.4f} ± {np.std(lhand_errors):.4f} mm</p>")
    if rhand_errors:
        html_lines.append(f"        <p><strong>Right Hand MPJPE:</strong> {np.mean(rhand_errors):.4f} ± {np.std(rhand_errors):.4f} mm</p>")
    if wholebody_errors:
        html_lines.append(f"        <p><strong>Wholebody MPJPE:</strong> {np.mean(wholebody_errors):.4f} ± {np.std(wholebody_errors):.4f} mm</p>")
    
    html_lines.append("    </div>")
    
    # Samples table
    html_lines.append("    <table>")
    html_lines.append("        <thead>")
    html_lines.append("            <tr>")
    html_lines.append("                <th>#</th>")
    html_lines.append("                <th>Sample ID</th>")
    html_lines.append("                <th>Images</th>")
    html_lines.append("                <th>MPJPE (mm)</th>")
    html_lines.append("                <th>3D Visualizations</th>")
    html_lines.append("            </tr>")
    html_lines.append("        </thead>")
    html_lines.append("        <tbody>")
    
    for idx, info in enumerate(samples_info):
        sample_idx = info['sample_idx']
        html_lines.append("            <tr>")
        html_lines.append(f"                <td>{idx + 1}</td>")
        html_lines.append(f"                <td style='font-size:11px;'>{sample_idx}</td>")
        
        # Images
        html_lines.append("                <td>")
        if info.get('image_file'):
            rel_path = os.path.relpath(info['image_file'], output_dir)
            html_lines.append(f"                    <a href='{rel_path}' target='_blank'><img src='{rel_path}' class='img-preview'></a>")
        html_lines.append("                </td>")
        
        # MPJPE values
        html_lines.append("                <td>")
        
        def error_class(val):
            if val < 0.1: return 'error-low'
            elif val < 1.0: return 'error-mid'
            else: return 'error-high'
        
        if info.get('body_mpjpe') is not None:
            err_class = error_class(info['body_mpjpe'])
            html_lines.append(f"                    <div>Body: <span class='{err_class}'>{info['body_mpjpe']:.4f}</span></div>")
        if info.get('left_hand_mpjpe') is not None:
            err_class = error_class(info['left_hand_mpjpe'])
            html_lines.append(f"                    <div>L.Hand: <span class='{err_class}'>{info['left_hand_mpjpe']:.4f}</span></div>")
        if info.get('right_hand_mpjpe') is not None:
            err_class = error_class(info['right_hand_mpjpe'])
            html_lines.append(f"                    <div>R.Hand: <span class='{err_class}'>{info['right_hand_mpjpe']:.4f}</span></div>")
        if info.get('wholebody_mpjpe') is not None:
            err_class = error_class(info['wholebody_mpjpe'])
            html_lines.append(f"                    <div><strong>Wholebody: <span class='{err_class}'>{info['wholebody_mpjpe']:.4f}</span></strong></div>")
        
        html_lines.append("                </td>")
        
        # 3D Visualization links
        html_lines.append("                <td class='links'>")
        if info.get('body_html'):
            rel_path = os.path.relpath(info['body_html'], output_dir)
            html_lines.append(f"                    <a href='{rel_path}' target='_blank'>Body</a>")
        if info.get('left_hand_html'):
            rel_path = os.path.relpath(info['left_hand_html'], output_dir)
            html_lines.append(f"                    <a href='{rel_path}' target='_blank'>L.Hand</a>")
        if info.get('right_hand_html'):
            rel_path = os.path.relpath(info['right_hand_html'], output_dir)
            html_lines.append(f"                    <a href='{rel_path}' target='_blank'>R.Hand</a>")
        if info.get('wholebody_html'):
            rel_path = os.path.relpath(info['wholebody_html'], output_dir)
            html_lines.append(f"                    <a href='{rel_path}' target='_blank'><strong>Wholebody</strong></a>")
        html_lines.append("                </td>")
        
        html_lines.append("            </tr>")
    
    html_lines.append("        </tbody>")
    html_lines.append("    </table>")
    html_lines.append("</body>")
    html_lines.append("</html>")
    
    # Write to file
    index_path = os.path.join(output_dir, 'index.html')
    with open(index_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html_lines))
    
    print(f"\n✅ Generated index page: {index_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize validation predictions')
    parser.add_argument('--pkl', type=str, 
                        default='./visualizations/val_predictions/val_predictions.pkl',
                        help='Path to saved predictions PKL file')
    parser.add_argument('--output-dir', type=str, 
                        default='./visualizations/val_predictions_viz',
                        help='Output directory for visualizations')
    parser.add_argument('--samples', type=int, default=20,
                        help='Number of random samples to visualize (default: 20)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("🎨 BEDLAM Dual-View Validation Predictions Visualization")
    print("=" * 80)
    
    # 读取预测结果
    print(f"\n📂 Loading predictions from: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        all_samples = pickle.load(f)
    
    print(f"   ✅ Loaded {len(all_samples)} samples")
    
    # 随机采样
    if args.samples is not None and args.samples < len(all_samples):
        import random
        random.seed(args.seed)
        indices = random.sample(range(len(all_samples)), args.samples)
        samples = [all_samples[i] for i in sorted(indices)]
        print(f"   🎲 Randomly selected {len(samples)} samples (seed={args.seed})")
        print(f"      Selected indices: {sorted(indices)[:10]}{'...' if len(indices) > 10 else ''}")
    else:
        samples = all_samples
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    images_dir = output_dir / 'images'
    html_dir = output_dir / 'html'
    smplx_dir = output_dir / 'smplx_params'
    
    images_dir.mkdir(exist_ok=True)
    html_dir.mkdir(exist_ok=True)
    smplx_dir.mkdir(exist_ok=True)
    
    print(f"\n🎯 Visualizing {len(samples)} samples...")
    print("=" * 80)
    
    # 统计误差
    mo2cap2_errors = []
    body_errors = []
    wholebody_errors = []
    left_hand_errors = []
    right_hand_errors = []
    
    # 用于生成index.html的信息
    samples_info = []
    
    for idx in range(len(samples)):
        sample = samples[idx]
        sample_idx = sample.get('sample_idx', idx)
        
        print(f"\n📍 Sample {idx + 1}/{len(samples)} (index: {sample_idx})")
        print("-" * 80)
        
        # 用于index.html的样本信息
        sample_info = {'sample_idx': sample_idx}
        
        # 1. 可视化图片
        if 'pov_image_file' in sample and 'third_image_file' in sample:
            pov_path = sample['pov_image_file']
            third_path = sample['third_image_file']
            
            output_img = images_dir / f'sample_{sample_idx}_images.png'
            visualize_images(pov_path, third_path, str(output_img))
            sample_info['image_file'] = str(output_img)
        
        # 2. 可视化Mo2Cap2关节（如果有）
        if 'gt_joints_mo2cap2' in sample and 'pred_joints_mo2cap2' in sample:
            gt_mo2cap2 = sample['gt_joints_mo2cap2']
            pred_mo2cap2 = sample['pred_joints_mo2cap2']
            
            output_html = html_dir / f'sample_{sample_idx}_mo2cap2.html'
            mean_err, max_err = visualize_comparison(
                gt_mo2cap2, pred_mo2cap2, 'mo2cap2',
                f'Sample {sample_idx} - Mo2Cap2 (15 joints)',
                str(output_html)
            )
            mo2cap2_errors.append(mean_err)
            print(f"     Mo2Cap2 MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
        
        # 3. ⭐ 可视化Body关节（25 joints, pelvis-centered）
        if 'gt_joints_body' in sample and 'pred_joints_body' in sample:
            gt_body = sample['gt_joints_body']
            pred_body = sample['pred_joints_body']
            
            output_html = html_dir / f'sample_{sample_idx}_body.html'
            mean_err, max_err = visualize_comparison(
                gt_body, pred_body, 'body',
                f'Sample {sample_idx} - Body Only (25 joints, pelvis-centered)',
                str(output_html)
            )
            body_errors.append(mean_err)
            sample_info['body_mpjpe'] = mean_err
            sample_info['body_html'] = str(output_html)
            print(f"     Body MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
        
        # 4. 可视化Wholebody关节（如果有）
        if 'gt_joints_wholebody' in sample and 'pred_joints_wholebody' in sample:
            gt_wholebody = sample['gt_joints_wholebody']
            pred_wholebody = sample['pred_joints_wholebody']
            
            output_html = html_dir / f'sample_{sample_idx}_wholebody.html'
            mean_err, max_err = visualize_comparison(
                gt_wholebody, pred_wholebody, 'wholebody',
                f'Sample {sample_idx} - Wholebody (55 joints)',
                str(output_html)
            )
            wholebody_errors.append(mean_err)
            print(f"     Wholebody MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
        
        # 5. ⭐ 可视化Left Hand Local关节
        if 'gt_joints_left_hand' in sample and 'pred_joints_left_hand' in sample:
            gt_left_hand = sample['gt_joints_left_hand']
            pred_left_hand = sample['pred_joints_left_hand']
            
            output_html = html_dir / f'sample_{sample_idx}_left_hand.html'
            mean_err, max_err = visualize_comparison(
                gt_left_hand, pred_left_hand, 'left_hand_local',
                f'Sample {sample_idx} - Left Hand Local (15 joints, wrist-centered)',
                str(output_html)
            )
            left_hand_errors.append(mean_err)
            sample_info['left_hand_mpjpe'] = mean_err
            sample_info['left_hand_html'] = str(output_html)
            print(f"     Left Hand Local MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
        
        # 6. ⭐ 可视化Right Hand Local关节
        if 'gt_joints_right_hand' in sample and 'pred_joints_right_hand' in sample:
            gt_right_hand = sample['gt_joints_right_hand']
            pred_right_hand = sample['pred_joints_right_hand']
            
            output_html = html_dir / f'sample_{sample_idx}_right_hand.html'
            mean_err, max_err = visualize_comparison(
                gt_right_hand, pred_right_hand, 'right_hand_local',
                f'Sample {sample_idx} - Right Hand Local (15 joints, wrist-centered)',
                str(output_html)
            )
            right_hand_errors.append(mean_err)
            sample_info['right_hand_mpjpe'] = mean_err
            sample_info['right_hand_html'] = str(output_html)
            print(f"     Right Hand Local MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
        
        # ⭐⭐⭐ 7. 新增：拼接并可视化完整的Wholebody (55 joints) ⭐⭐⭐
        if ('gt_joints_body' in sample and 'pred_joints_body' in sample and
            'gt_joints_left_hand' in sample and 'pred_joints_left_hand' in sample and
            'gt_joints_right_hand' in sample and 'pred_joints_right_hand' in sample):
            
            # 拼接GT wholebody
            gt_wholebody_stitched = stitch_wholebody_joints(
                sample['gt_joints_body'],
                sample['gt_joints_left_hand'],
                sample['gt_joints_right_hand']
            )
            
            # 拼接Pred wholebody
            pred_wholebody_stitched = stitch_wholebody_joints(
                sample['pred_joints_body'],
                sample['pred_joints_left_hand'],
                sample['pred_joints_right_hand']
            )
            
            output_html = html_dir / f'sample_{sample_idx}_wholebody_stitched.html'
            mean_err, max_err = visualize_comparison(
                gt_wholebody_stitched, pred_wholebody_stitched, 'wholebody',
                f'Sample {sample_idx} - Wholebody Stitched (55 joints: Body+Hands)',
                str(output_html)
            )
            wholebody_errors.append(mean_err)
            sample_info['wholebody_mpjpe'] = mean_err
            sample_info['wholebody_html'] = str(output_html)
            print(f"     Wholebody Stitched MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
        
        # 8. 保存SMPLX参数
        if 'pred_smplx_params' in sample:
            output_npz = smplx_dir / f'sample_{sample_idx}_pred_smplx.npz'
            save_smplx_params(sample['pred_smplx_params'], str(output_npz))
        
        if 'gt_smplx_params' in sample:
            output_npz = smplx_dir / f'sample_{sample_idx}_gt_smplx.npz'
            save_smplx_params(sample['gt_smplx_params'], str(output_npz))
        
        # 收集样本信息用于index.html
        samples_info.append(sample_info)
    
    # 打印统计信息
    print("\n" + "=" * 80)
    print("📊 Summary Statistics")
    print("=" * 80)
    
    if mo2cap2_errors:
        print(f"Mo2Cap2 MPJPE:")
        print(f"  Mean: {np.mean(mo2cap2_errors):.4f} mm")
        print(f"  Std:  {np.std(mo2cap2_errors):.4f} mm")
        print(f"  Min:  {np.min(mo2cap2_errors):.4f} mm")
        print(f"  Max:  {np.max(mo2cap2_errors):.4f} mm")
    
    if body_errors:
        print(f"\n⭐ Body (25 joints) MPJPE:")
        print(f"  Mean: {np.mean(body_errors):.4f} mm")
        print(f"  Std:  {np.std(body_errors):.4f} mm")
        print(f"  Min:  {np.min(body_errors):.4f} mm")
        print(f"  Max:  {np.max(body_errors):.4f} mm")
    
    if wholebody_errors:
        print(f"\nWholebody (55 joints) MPJPE:")
        print(f"  Mean: {np.mean(wholebody_errors):.4f} mm")
        print(f"  Std:  {np.std(wholebody_errors):.4f} mm")
        print(f"  Min:  {np.min(wholebody_errors):.4f} mm")
        print(f"  Max:  {np.max(wholebody_errors):.4f} mm")
    
    if left_hand_errors:
        print(f"\n⭐ Left Hand Local (15 joints) MPJPE:")
        print(f"  Mean: {np.mean(left_hand_errors):.4f} mm")
        print(f"  Std:  {np.std(left_hand_errors):.4f} mm")
        print(f"  Min:  {np.min(left_hand_errors):.4f} mm")
        print(f"  Max:  {np.max(left_hand_errors):.4f} mm")
    
    if right_hand_errors:
        print(f"\n⭐ Right Hand Local (15 joints) MPJPE:")
        print(f"  Mean: {np.mean(right_hand_errors):.4f} mm")
        print(f"  Std:  {np.std(right_hand_errors):.4f} mm")
        print(f"  Min:  {np.min(right_hand_errors):.4f} mm")
        print(f"  Max:  {np.max(right_hand_errors):.4f} mm")
    
    print("\n" + "=" * 80)
    print(f"✅ Visualization complete!")
    print(f"   📁 Images:       {images_dir}")
    print(f"   📁 3D HTML:      {html_dir}")
    print(f"   📁 SMPLX params: {smplx_dir}")
    print("=" * 80)
    
    # 生成index.html汇总页面
    generate_index_html(samples_info, str(output_dir))
    print(f"\n🌐 Open in browser: {output_dir / 'index.html'}")
    print("=" * 80)


if __name__ == '__main__':
    main()
