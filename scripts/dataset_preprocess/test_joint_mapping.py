"""
测试和可视化SMPLX到Mo2Cap2的关节映射

功能：
1. 加载原始BEDLAM数据（图像 + SMPLX参数）
2. 进行SMPLX前向传播，得到127个关节
3. 提取Mo2Cap2的15个关节
4. 可视化对比：
   - 原图 + SMPLX所有关节点（红色，无连线）
   - 原图 + Mo2Cap2关节点（蓝色，有连线）
5. 3D可视化Mo2Cap2骨架结构

用法：
python scripts/dataset_preprocess/test_joint_mapping.py \
    --img_path data/my_bedlam_ego/images/seq_000000_frame_0002_ego.png \
    --npz_path /path/to/seq_000000.npz \
    --frame_idx 0 \
    --smplx_model_dir human_models/smplx \
    --output_dir visualizations/joint_mapping_test
"""

import argparse
import os
import sys
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def load_smplx_model(smplx_model_dir, gender='neutral', device='cuda'):
    """加载SMPLX模型"""
    try:
        import smplx
    except ImportError:
        print("❌ Error: smplx library not found. Install with: pip install smplx")
        sys.exit(1)
    
    if smplx_model_dir.endswith('/smplx') or smplx_model_dir.endswith('\\smplx'):
        model_path = os.path.dirname(smplx_model_dir)
    else:
        model_path = smplx_model_dir
    
    model = smplx.create(
        model_path=model_path,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False,
        flat_hand_mean=False,
        use_hands=True,
        use_face=True,
    ).to(device)
    
    return model


def smplx_forward(smplx_model, smplx_params, device='cuda'):
    """SMPLX前向传播"""
    batch_params = {}
    for key, val in smplx_params.items():
        if isinstance(val, np.ndarray):
            batch_params[key] = torch.from_numpy(val).float().to(device).unsqueeze(0)
        else:
            batch_params[key] = torch.tensor(val).float().to(device).unsqueeze(0)
    
    # Reshape body_pose
    if 'body_pose' in batch_params:
        if len(batch_params['body_pose'].shape) == 3:
            batch_params['body_pose'] = batch_params['body_pose'].reshape(1, -1)
    
    # Hand poses
    for hand_key in ['left_hand_pose', 'right_hand_pose']:
        if hand_key in batch_params:
            if len(batch_params[hand_key].shape) == 1:
                batch_params[hand_key] = batch_params[hand_key].unsqueeze(0)
            elif len(batch_params[hand_key].shape) == 3:
                batch_params[hand_key] = batch_params[hand_key].reshape(1, -1)
    
    with torch.no_grad():
        output = smplx_model(**batch_params, return_verts=True)
    
    joints = output.joints[0].cpu().numpy()  # (127, 3)
    return joints


def extract_mo2cap2_joints(smplx_joints):
    """从SMPLX提取Mo2Cap2关节（与preprocess脚本中的函数完全相同）"""
    mo2cap2_from_smplx_mapping = [
        12,  # Mo2Cap2[0]: neck          <- SMPLX[12]: neck
        17,  # Mo2Cap2[1]: right_shoulder <- SMPLX[17]: right_shoulder
        19,  # Mo2Cap2[2]: right_elbow    <- SMPLX[19]: right_elbow
        21,  # Mo2Cap2[3]: right_wrist    <- SMPLX[21]: right_wrist
        16,  # Mo2Cap2[4]: left_shoulder  <- SMPLX[16]: left_shoulder
        18,  # Mo2Cap2[5]: left_elbow     <- SMPLX[18]: left_elbow
        20,  # Mo2Cap2[6]: left_wrist     <- SMPLX[20]: left_wrist
         2,  # Mo2Cap2[7]: right_hip      <- SMPLX[2]:  right_hip
         5,  # Mo2Cap2[8]: right_knee     <- SMPLX[5]:  right_knee
         8,  # Mo2Cap2[9]: right_ankle    <- SMPLX[8]:  right_ankle
        11,  # Mo2Cap2[10]: right_foot    <- SMPLX[11]: right_foot
         1,  # Mo2Cap2[11]: left_hip      <- SMPLX[1]:  left_hip
         4,  # Mo2Cap2[12]: left_knee     <- SMPLX[4]:  left_knee
         7,  # Mo2Cap2[13]: left_ankle    <- SMPLX[7]:  left_ankle
        10,  # Mo2Cap2[14]: left_foot     <- SMPLX[10]: left_foot
    ]
    
    mo2cap2_joints = smplx_joints[mo2cap2_from_smplx_mapping]
    return mo2cap2_joints


def get_mo2cap2_skeleton():
    """Mo2Cap2骨架连接"""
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


def visualize_joints_on_image(img, joints_3d, title, connections=None, joint_names=None):
    """在图像上绘制关节点（简单透视投影）"""
    img_vis = img.copy()
    h, w = img.shape[:2]
    
    # 简单透视投影（假设相机在原点）
    fx, fy = 600, 600
    cx, cy = w // 2, h // 2
    
    joints_2d = []
    for joint in joints_3d:
        x, y, z = joint
        if z > 0:
            u = int(fx * x / z + cx)
            v = int(fy * y / z + cy)
            joints_2d.append([u, v])
        else:
            joints_2d.append([-1, -1])
    
    joints_2d = np.array(joints_2d)
    
    # 绘制连接线
    if connections is not None:
        for start_idx, end_idx in connections:
            pt1 = joints_2d[start_idx]
            pt2 = joints_2d[end_idx]
            if (pt1[0] >= 0 and pt1[1] >= 0 and 
                pt2[0] >= 0 and pt2[1] >= 0 and
                0 <= pt1[0] < w and 0 <= pt1[1] < h and
                0 <= pt2[0] < w and 0 <= pt2[1] < h):
                cv2.line(img_vis, tuple(pt1), tuple(pt2), (0, 255, 0), 2)
    
    # 绘制关节点
    for i, (u, v) in enumerate(joints_2d):
        if 0 <= u < w and 0 <= v < h:
            color = (0, 0, 255) if connections is None else (255, 0, 0)
            cv2.circle(img_vis, (int(u), int(v)), 5, color, -1)
            # 添加关节编号或名称
            label = str(i) if joint_names is None else f"{i}:{joint_names[i][:3]}"
            cv2.putText(img_vis, label, (int(u)+5, int(v)-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
    
    return img_vis


def visualize_3d_skeleton(joints_3d, connections, joint_names, title):
    """3D骨架可视化（静态图）"""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制连接线
    for start_idx, end_idx in connections:
        xs = [joints_3d[start_idx, 0], joints_3d[end_idx, 0]]
        ys = [joints_3d[start_idx, 1], joints_3d[end_idx, 1]]
        zs = [joints_3d[start_idx, 2], joints_3d[end_idx, 2]]
        ax.plot(xs, ys, zs, 'b-', linewidth=2, alpha=0.6)
    
    # 绘制关节点
    ax.scatter(joints_3d[:, 0], joints_3d[:, 1], joints_3d[:, 2],
              c='red', marker='o', s=50, alpha=0.8)
    
    # 标注
    for i, name in enumerate(joint_names):
        ax.text(joints_3d[i, 0], joints_3d[i, 1], joints_3d[i, 2],
               f"{i}:{name}", fontsize=7)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    
    # 设置相等的坐标轴范围（扩大1.5倍确保所有关节都可见）
    max_range = np.array([
        joints_3d[:, 0].max() - joints_3d[:, 0].min(),
        joints_3d[:, 1].max() - joints_3d[:, 1].min(),
        joints_3d[:, 2].max() - joints_3d[:, 2].min()
    ]).max() / 2.0
    
    # 增加50%的padding确保ankle和foot在范围内
    max_range *= 1.5
    
    mid = joints_3d.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    return fig


def visualize_3d_skeleton_interactive(joints_3d, connections, joint_names, title, output_html):
    """交互式3D骨架可视化（使用Plotly）"""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("⚠️  Plotly未安装，跳过交互式可视化")
        print("   安装方法: pip install plotly")
        return None
    
    # 创建连接线的数据
    edge_x = []
    edge_y = []
    edge_z = []
    
    for start_idx, end_idx in connections:
        edge_x.extend([joints_3d[start_idx, 0], joints_3d[end_idx, 0], None])
        edge_y.extend([joints_3d[start_idx, 1], joints_3d[end_idx, 1], None])
        edge_z.extend([joints_3d[start_idx, 2], joints_3d[end_idx, 2], None])
    
    # 创建连接线trace
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='blue', width=4),
        hoverinfo='none',
        name='Skeleton'
    )
    
    # 创建关节点trace
    node_trace = go.Scatter3d(
        x=joints_3d[:, 0],
        y=joints_3d[:, 1],
        z=joints_3d[:, 2],
        mode='markers+text',
        marker=dict(
            size=8,
            color='red',
            line=dict(color='darkred', width=2)
        ),
        text=[f"{i}:{name}" for i, name in enumerate(joint_names)],
        textposition="top center",
        textfont=dict(size=10),
        hovertemplate='<b>%{text}</b><br>' +
                      'X: %{x:.4f} m<br>' +
                      'Y: %{y:.4f} m<br>' +
                      'Z: %{z:.4f} m<br>' +
                      '<extra></extra>',
        name='Joints'
    )
    
    # 创建图形
    fig = go.Figure(data=[edge_trace, node_trace])
    
    # 设置布局（扩大1.5倍确保所有关节都可见）
    max_range = np.array([
        joints_3d[:, 0].max() - joints_3d[:, 0].min(),
        joints_3d[:, 1].max() - joints_3d[:, 1].min(),
        joints_3d[:, 2].max() - joints_3d[:, 2].min()
    ]).max() / 2.0
    
    # 增加50%的padding确保ankle和foot在范围内
    max_range *= 1.5
    
    mid = joints_3d.mean(axis=0)
    
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center',
            font=dict(size=20)
        ),
        scene=dict(
            xaxis=dict(
                title='X (m)',
                range=[mid[0] - max_range, mid[0] + max_range],
                backgroundcolor="rgb(230, 230,230)",
                gridcolor="white",
                showbackground=True,
            ),
            yaxis=dict(
                title='Y (m)',
                range=[mid[1] - max_range, mid[1] + max_range],
                backgroundcolor="rgb(230, 230,230)",
                gridcolor="white",
                showbackground=True,
            ),
            zaxis=dict(
                title='Z (m)',
                range=[mid[2] - max_range, mid[2] + max_range],
                backgroundcolor="rgb(230, 230,230)",
                gridcolor="white",
                showbackground=True,
            ),
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=1200,
        height=900,
        showlegend=True
    )
    
    # 保存为HTML文件
    fig.write_html(output_html)
    print(f"   💾 保存交互式3D可视化: {output_html}")
    print(f"      在浏览器中打开即可旋转、缩放和拖动查看")
    
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_path', required=True, help='Image path')
    parser.add_argument('--npz_path', required=True, help='NPZ file path')
    parser.add_argument('--frame_idx', type=int, default=0, help='Frame index in NPZ')
    parser.add_argument('--smplx_model_dir', required=True, help='SMPLX model directory')
    parser.add_argument('--output_dir', default='visualizations/joint_mapping_test',
                       help='Output directory')
    parser.add_argument('--cpu', action='store_true', help='Use CPU')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("🧪 测试SMPLX到Mo2Cap2关节映射")
    print("=" * 80)
    
    # 1. 加载图像
    print(f"\n📷 加载图像: {args.img_path}")
    img = cv2.imread(args.img_path)
    if img is None:
        print(f"❌ 无法加载图像")
        sys.exit(1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    print(f"   图像尺寸: {img.shape}")
    
    # 2. 加载NPZ数据
    print(f"\n📦 加载NPZ: {args.npz_path}")
    npz_data = np.load(args.npz_path, allow_pickle=True)
    
    # BEDLAM NPZ数据已经是numpy数组
    betas = npz_data['betas']
    poses = npz_data['poses']  # Shape: (N, 165)
    global_ori = npz_data['global_ori']  # Shape: (N, 3)
    trans = npz_data['trans']  # Shape: (N, 3)
    gender = npz_data['gender'].item() if npz_data['gender'].shape == () else npz_data['gender']
    
    print(f"   Gender: {gender}")
    print(f"   Total frames: {len(poses)}")
    print(f"   Frame index: {args.frame_idx}")
    print(f"   Poses shape: {poses.shape}")
    print(f"   Global_ori shape: {global_ori.shape}")
    print(f"   Trans shape: {trans.shape}")
    
    # 3. 提取该帧的SMPLX参数
    frame_pose = poses[args.frame_idx]  # (165,)
    frame_global_ori = global_ori[args.frame_idx]  # (3,)
    frame_trans = trans[args.frame_idx]  # (3,)
    
    print(f"\n   帧 {args.frame_idx} 的参数:")
    print(f"   Global_orient: {frame_global_ori}")
    print(f"   Transl: {frame_trans}")
    print(f"   Pose (前10维): {frame_pose[:10]}")
    
    # BEDLAM的poses包含165维:
    # poses[:3] 是global_orient的副本
    # poses[3:66] 是body_pose (63维)
    # poses[66:111] 是left_hand_pose (45维)
    # poses[111:156] 是right_hand_pose (45维)
    # poses[156:159] 是jaw_pose (3维)
    # poses[159:162] 是leye_pose (3维)
    # poses[162:165] 是reye_pose (3维)
    
    smplx_params = {
        'body_pose': frame_pose[3:66].astype(np.float32),
        'left_hand_pose': frame_pose[66:111].astype(np.float32),
        'right_hand_pose': frame_pose[111:156].astype(np.float32),
        'jaw_pose': frame_pose[156:159].astype(np.float32),
        'leye_pose': frame_pose[159:162].astype(np.float32),
        'reye_pose': frame_pose[162:165].astype(np.float32),
        'betas': betas.astype(np.float32),
        'global_orient': frame_global_ori.astype(np.float32),
        'transl': frame_trans.astype(np.float32),
    }
    
    print(f"   Body_pose shape: {smplx_params['body_pose'].shape}")
    print(f"   Left_hand_pose shape: {smplx_params['left_hand_pose'].shape}")
    print(f"   Right_hand_pose shape: {smplx_params['right_hand_pose'].shape}")
    
    # 4. 加载SMPLX模型并前向传播
    print(f"\n🤖 加载SMPLX模型...")
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"   Device: {device}")
    
    smplx_model = load_smplx_model(args.smplx_model_dir, gender=gender, device=device)
    
    print(f"\n🔄 SMPLX前向传播...")
    smplx_joints = smplx_forward(smplx_model, smplx_params, device=device)
    print(f"   SMPLX关节数: {smplx_joints.shape[0]}")
    print(f"   前25个关节范围: X=[{smplx_joints[:25, 0].min():.3f}, {smplx_joints[:25, 0].max():.3f}], "
          f"Y=[{smplx_joints[:25, 1].min():.3f}, {smplx_joints[:25, 1].max():.3f}], "
          f"Z=[{smplx_joints[:25, 2].min():.3f}, {smplx_joints[:25, 2].max():.3f}]")
    
    # 5. 提取Mo2Cap2关节
    print(f"\n🎯 提取Mo2Cap2关节...")
    mo2cap2_joints = extract_mo2cap2_joints(smplx_joints)
    print(f"   Mo2Cap2关节数: {mo2cap2_joints.shape[0]}")
    print(f"   Mo2Cap2关节范围: X=[{mo2cap2_joints[:, 0].min():.3f}, {mo2cap2_joints[:, 0].max():.3f}], "
          f"Y=[{mo2cap2_joints[:, 1].min():.3f}, {mo2cap2_joints[:, 1].max():.3f}], "
          f"Z=[{mo2cap2_joints[:, 2].min():.3f}, {mo2cap2_joints[:, 2].max():.3f}]")
    
    # 6. 可视化
    print(f"\n🎨 生成可视化...")
    
    connections, joint_names = get_mo2cap2_skeleton()
    
    # 6.1 SMPLX所有关节（前55个，红色点，无连线）
    img_smplx = visualize_joints_on_image(
        img_rgb, smplx_joints[:55], 
        "SMPLX Joints (first 55)", 
        connections=None
    )
    
    # 6.2 Mo2Cap2关节（蓝色点 + 绿色连线）
    img_mo2cap2 = visualize_joints_on_image(
        img_rgb, mo2cap2_joints,
        "Mo2Cap2 Joints (15)",
        connections=connections,
        joint_names=joint_names
    )
    
    # 6.3 并排对比
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    axes[0].imshow(img_smplx)
    axes[0].set_title("SMPLX Joints (first 55)\nRed dots, no connections", fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(img_mo2cap2)
    axes[1].set_title("Mo2Cap2 Joints (15)\nRed dots + Green connections", fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    output_2d = os.path.join(args.output_dir, 'joint_mapping_comparison.png')
    plt.savefig(output_2d, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   💾 保存2D对比图: {output_2d}")
    
    # 6.4 3D Mo2Cap2骨架（静态图）
    fig_3d = visualize_3d_skeleton(mo2cap2_joints, connections, joint_names,
                                   "Mo2Cap2 3D Skeleton (15 joints)")
    output_3d = os.path.join(args.output_dir, 'mo2cap2_3d_skeleton.png')
    fig_3d.savefig(output_3d, dpi=150, bbox_inches='tight')
    plt.close(fig_3d)
    print(f"   💾 保存3D骨架图: {output_3d}")
    
    # 6.5 交互式3D Mo2Cap2骨架
    output_html = os.path.join(args.output_dir, 'mo2cap2_3d_skeleton_interactive.html')
    visualize_3d_skeleton_interactive(mo2cap2_joints, connections, joint_names,
                                     "Mo2Cap2 3D Skeleton (Interactive)", output_html)
    
    # 6.6 交互式SMPLX关节（前25个）
    output_html_smplx = os.path.join(args.output_dir, 'smplx_joints_interactive.html')
    smplx_joint_names_subset = [
        'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee',
        'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
        'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar',
        'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'jaw', 'left_eye', 'right_eye'
    ]
    # SMPLX连接（简化版）
    smplx_connections = [
        (0, 1), (0, 2), (0, 3),  # pelvis to hips and spine
        (1, 4), (2, 5),  # hips to knees
        (3, 6), (6, 9),  # spine chain
        (4, 7), (5, 8),  # knees to ankles
        (7, 10), (8, 11),  # ankles to feet
        (9, 12), (12, 15),  # spine to neck to head
        (12, 13), (12, 14),  # neck to collars
        (13, 16), (14, 17),  # collars to shoulders
        (16, 18), (17, 19),  # shoulders to elbows
        (18, 20), (19, 21),  # elbows to wrists
    ]
    visualize_3d_skeleton_interactive(smplx_joints[:25], smplx_connections, 
                                     smplx_joint_names_subset,
                                     "SMPLX Joints (first 25, Interactive)", 
                                     output_html_smplx)
    
    # 7. 打印Mo2Cap2关节坐标
    print(f"\n📊 Mo2Cap2关节坐标:")
    print(f"{'ID':<4} {'Name':<20} {'X':>10} {'Y':>10} {'Z':>10}")
    print("-" * 50)
    for i, name in enumerate(joint_names):
        x, y, z = mo2cap2_joints[i]
        print(f"{i:<4} {name:<20} {x:10.4f} {y:10.4f} {z:10.4f}")
    
    print(f"\n✅ 测试完成！请查看:")
    print(f"   - {output_2d}")
    print(f"   - {output_3d}")
    print(f"   - {output_html} (交互式，可旋转拖动)")
    print(f"   - {output_html_smplx} (SMPLX完整骨架)")
    print(f"\n💡 检查要点:")
    print(f"   1. 2D投影是否合理（红点应该在人体上）")
    print(f"   2. Mo2Cap2骨架连接是否正确")
    print(f"   3. 3D骨架结构是否符合人体解剖学")
    print(f"\n🎮 交互式查看:")
    print(f"   在浏览器中打开HTML文件，可以:")
    print(f"   - 🖱️  鼠标拖动旋转视角")
    print(f"   - 🔍 滚轮缩放")
    print(f"   - 📌 悬停在关节点上查看坐标")
    print(f"   - 🔄 双击重置视角")


if __name__ == '__main__':
    main()
