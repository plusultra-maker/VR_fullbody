"""
批量可视化验证帧的SMPLX FK结果

针对verification_samples中的序列，批量生成可视化结果
用于检查preprocess脚本中的FK是否正确
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import from test_joint_mapping
from test_joint_mapping import (
    load_smplx_model,
    smplx_forward,
    extract_mo2cap2_joints,
    get_mo2cap2_skeleton,
    visualize_joints_on_image,
    visualize_3d_skeleton,
    visualize_3d_skeleton_interactive
)

import numpy as np
import cv2
import matplotlib.pyplot as plt


def parse_frames_txt(frames_txt_path):
    """
    解析FRAMES.txt文件，提取帧信息
    
    Returns:
        list of dict: [
            {
                'frame_idx': 17,
                'pov_img': 'images_pov/seq_000057_frame_0017_ego.png',
                '3rd_img': 'images_3rd/seq_000057_frame_0017_3rd.png'
            },
            ...
        ]
    """
    frames = []
    with open(frames_txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_frame = None
    for line in lines:
        line = line.strip()
        if line.startswith('帧索引:'):
            if current_frame is not None:
                frames.append(current_frame)
            frame_idx = int(line.split(':')[1].strip())
            current_frame = {'frame_idx': frame_idx}
        elif line.startswith('POV图像:'):
            if current_frame is not None:
                current_frame['pov_img'] = line.split(':')[1].strip()
        elif line.startswith('3rd图像:'):
            if current_frame is not None:
                current_frame['3rd_img'] = line.split(':')[1].strip()
    
    if current_frame is not None:
        frames.append(current_frame)
    
    return frames


def visualize_single_frame(seq_dir, seq_id, frame_info, smplx_model, output_dir, device='cuda'):
    """
    可视化单帧的SMPLX FK结果
    
    Args:
        seq_dir: 序列目录路径
        seq_id: 序列ID (如 '000057')
        frame_info: 帧信息字典
        smplx_model: SMPLX模型
        output_dir: 输出目录
        device: 设备
    """
    frame_idx = frame_info['frame_idx']
    print(f"\n{'='*60}")
    print(f"📸 处理帧 {frame_idx}")
    print(f"{'='*60}")
    
    # 1. 加载NPZ数据
    npz_path = os.path.join(seq_dir, f'seq_{seq_id}.npz')
    npz_data = np.load(npz_path, allow_pickle=True)
    
    # BEDLAM NPZ数据已经是numpy数组，直接使用
    betas = npz_data['betas']
    poses = npz_data['poses']  # Shape: (N, 165)
    global_ori = npz_data['global_ori']  # Shape: (N, 3)
    trans = npz_data['trans']  # Shape: (N, 3)
    
    print(f"   📦 NPZ数据形状:")
    print(f"      betas: {betas.shape}")
    print(f"      poses: {poses.shape}")
    print(f"      global_ori: {global_ori.shape}")
    print(f"      trans: {trans.shape}")
    
    # 2. 提取该帧的SMPLX参数
    frame_pose = poses[frame_idx]  # (165,)
    frame_global_ori = global_ori[frame_idx]  # (3,)
    frame_trans = trans[frame_idx]  # (3,)
    
    print(f"\n   📊 帧 {frame_idx} 的SMPLX参数:")
    print(f"      Global_orient: {frame_global_ori}")
    print(f"      Transl: {frame_trans}")
    print(f"      Pose (前10维): {frame_pose[:10]}")
    print(f"      Betas (前5维): {betas[:5]}")
    
    # 重要：BEDLAM的poses包含165维
    # poses[:3] 通常是global_orient的副本，body_pose从poses[3:]开始
    # 但为了保险，我们分别使用：
    # - global_orient: 从global_ori字段获取
    # - body_pose: poses[3:66] (63维，21个关节×3)
    # - left_hand_pose: poses[66:111] (45维)
    # - right_hand_pose: poses[111:156] (45维)
    # - jaw_pose: poses[156:159] (3维)
    # - leye_pose: poses[159:162] (3维)
    # - reye_pose: poses[162:165] (3维)
    
    smplx_params = {
        'body_pose': frame_pose[3:66].astype(np.float32),  # 从第3维开始取63维
        'left_hand_pose': frame_pose[66:111].astype(np.float32),  # 45维
        'right_hand_pose': frame_pose[111:156].astype(np.float32),  # 45维
        'jaw_pose': frame_pose[156:159].astype(np.float32),  # 3维
        'leye_pose': frame_pose[159:162].astype(np.float32),  # 3维
        'reye_pose': frame_pose[162:165].astype(np.float32),  # 3维
        'betas': betas.astype(np.float32),
        'global_orient': frame_global_ori.astype(np.float32),
        'transl': frame_trans.astype(np.float32),
    }
    
    print(f"      Body_pose shape: {smplx_params['body_pose'].shape}")
    print(f"      Left_hand_pose shape: {smplx_params['left_hand_pose'].shape}")
    print(f"      Right_hand_pose shape: {smplx_params['right_hand_pose'].shape}")
    
    # 3. SMPLX前向传播
    print(f"   🔄 SMPLX前向传播...")
    smplx_joints = smplx_forward(smplx_model, smplx_params, device=device)
    print(f"      SMPLX关节数: {smplx_joints.shape[0]}")
    
    # 4. 提取Mo2Cap2关节
    mo2cap2_joints = extract_mo2cap2_joints(smplx_joints)
    print(f"      Mo2Cap2关节数: {mo2cap2_joints.shape[0]}")
    
    # 5. 加载图像
    pov_img_path = os.path.join(seq_dir, frame_info['pov_img'])
    third_img_path = os.path.join(seq_dir, frame_info['3rd_img'])
    
    pov_img = cv2.imread(pov_img_path)
    third_img = cv2.imread(third_img_path)
    
    if pov_img is None:
        print(f"      ⚠️ 无法加载POV图像: {pov_img_path}")
        return
    if third_img is None:
        print(f"      ⚠️ 无法加载3rd图像: {third_img_path}")
        return
    
    pov_img_rgb = cv2.cvtColor(pov_img, cv2.COLOR_BGR2RGB)
    third_img_rgb = cv2.cvtColor(third_img, cv2.COLOR_BGR2RGB)
    
    # 6. 可视化
    print(f"   🎨 生成可视化...")
    connections, joint_names = get_mo2cap2_skeleton()
    
    # 创建输出子目录
    frame_output_dir = os.path.join(output_dir, f'frame_{frame_idx:04d}')
    os.makedirs(frame_output_dir, exist_ok=True)
    
    # 6.1 POV视角 - SMPLX所有关节
    img_pov_smplx = visualize_joints_on_image(
        pov_img_rgb, smplx_joints[:55],
        f"POV - SMPLX Joints (first 55) - Frame {frame_idx}",
        connections=None
    )
    
    # 6.2 POV视角 - Mo2Cap2关节
    img_pov_mo2cap2 = visualize_joints_on_image(
        pov_img_rgb, mo2cap2_joints,
        f"POV - Mo2Cap2 Joints (15) - Frame {frame_idx}",
        connections=connections,
        joint_names=joint_names
    )
    
    # 6.3 3rd视角 - SMPLX所有关节
    img_3rd_smplx = visualize_joints_on_image(
        third_img_rgb, smplx_joints[:55],
        f"3rd - SMPLX Joints (first 55) - Frame {frame_idx}",
        connections=None
    )
    
    # 6.4 3rd视角 - Mo2Cap2关节
    img_3rd_mo2cap2 = visualize_joints_on_image(
        third_img_rgb, mo2cap2_joints,
        f"3rd - Mo2Cap2 Joints (15) - Frame {frame_idx}",
        connections=connections,
        joint_names=joint_names
    )
    
    # 6.5 保存2D对比图（2x2网格）
    fig, axes = plt.subplots(2, 2, figsize=(20, 20))
    
    axes[0, 0].imshow(img_pov_smplx)
    axes[0, 0].set_title(f"POV - SMPLX (55 joints)\nFrame {frame_idx}", fontsize=14)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_pov_mo2cap2)
    axes[0, 1].set_title(f"POV - Mo2Cap2 (15 joints)\nFrame {frame_idx}", fontsize=14)
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(img_3rd_smplx)
    axes[1, 0].set_title(f"3rd - SMPLX (55 joints)\nFrame {frame_idx}", fontsize=14)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_3rd_mo2cap2)
    axes[1, 1].set_title(f"3rd - Mo2Cap2 (15 joints)\nFrame {frame_idx}", fontsize=14)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    output_2d = os.path.join(frame_output_dir, f'comparison_2d_frame_{frame_idx:04d}.png')
    plt.savefig(output_2d, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      💾 保存2D对比图: {output_2d}")
    
    # 6.6 SMPLX 3D可视化（前25个关节，带完整骨架和名称）
    smplx_joint_names_subset = [
        'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee',
        'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
        'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar',
        'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'jaw', 'left_eye', 'right_eye'
    ]
    
    # SMPLX骨架连接（前25个关节）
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
    
    # 静态3D SMPLX骨架
    fig_3d_smplx = visualize_3d_skeleton(
        smplx_joints[:25], smplx_connections, smplx_joint_names_subset,
        f"SMPLX 3D Skeleton (first 25 joints) - Frame {frame_idx}"
    )
    output_3d_smplx = os.path.join(frame_output_dir, f'smplx_3d_frame_{frame_idx:04d}.png')
    fig_3d_smplx.savefig(output_3d_smplx, dpi=150, bbox_inches='tight')
    plt.close(fig_3d_smplx)
    print(f"      💾 保存SMPLX 3D骨架图: {output_3d_smplx}")
    
    # 交互式3D SMPLX骨架
    output_html_smplx = os.path.join(frame_output_dir, f'smplx_3d_interactive_frame_{frame_idx:04d}.html')
    visualize_3d_skeleton_interactive(
        smplx_joints[:25], smplx_connections, smplx_joint_names_subset,
        f"SMPLX 3D Skeleton (first 25 joints) - Frame {frame_idx} (Interactive)",
        output_html_smplx
    )
    
    # 6.7 3D Mo2Cap2骨架可视化（静态）
    fig_3d = visualize_3d_skeleton(
        mo2cap2_joints, connections, joint_names,
        f"Mo2Cap2 3D Skeleton - Frame {frame_idx}"
    )
    output_3d = os.path.join(frame_output_dir, f'mo2cap2_3d_frame_{frame_idx:04d}.png')
    fig_3d.savefig(output_3d, dpi=150, bbox_inches='tight')
    plt.close(fig_3d)
    print(f"      💾 保存Mo2Cap2 3D骨架图: {output_3d}")
    
    # 6.8 交互式3D Mo2Cap2骨架
    output_html = os.path.join(frame_output_dir, f'mo2cap2_3d_interactive_frame_{frame_idx:04d}.html')
    visualize_3d_skeleton_interactive(
        mo2cap2_joints, connections, joint_names,
        f"Mo2Cap2 3D Skeleton - Frame {frame_idx} (Interactive)",
        output_html
    )
    
    # 6.9 保存并打印SMPLX关节坐标（前25个）
    coord_file = os.path.join(frame_output_dir, f'coordinates_frame_{frame_idx:04d}.txt')
    with open(coord_file, 'w', encoding='utf-8') as f:
        f.write(f"=" * 80 + "\n")
        f.write(f"帧 {frame_idx} - 3D关节坐标\n")
        f.write(f"=" * 80 + "\n\n")
        
        f.write(f"SMPLX参数:\n")
        f.write(f"  Global_orient: {frame_global_ori}\n")
        f.write(f"  Transl: {frame_trans}\n")
        f.write(f"  Betas (前5维): {betas[:5]}\n")
        f.write(f"\n")
        
        f.write(f"SMPLX关节坐标 (前25个):\n")
        f.write(f"{'ID':<4} {'Name':<20} {'X':>12} {'Y':>12} {'Z':>12}\n")
        f.write(f"{'-'*60}\n")
        for i in range(min(25, len(smplx_joints))):
            name = smplx_joint_names_subset[i] if i < len(smplx_joint_names_subset) else f"joint_{i}"
            x, y, z = smplx_joints[i]
            f.write(f"{i:<4} {name:<20} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        
        f.write(f"\n\nMo2Cap2关节坐标 (15个):\n")
        f.write(f"{'ID':<4} {'Name':<20} {'X':>12} {'Y':>12} {'Z':>12} {'From_SMPLX':<15}\n")
        f.write(f"{'-'*75}\n")
        mo2cap2_from_smplx_mapping = [12, 17, 19, 21, 16, 18, 20, 2, 5, 8, 11, 1, 4, 7, 10]
        for i, name in enumerate(joint_names):
            x, y, z = mo2cap2_joints[i]
            smplx_idx = mo2cap2_from_smplx_mapping[i]
            f.write(f"{i:<4} {name:<20} {x:12.6f} {y:12.6f} {z:12.6f} SMPLX[{smplx_idx}]\n")
        
        f.write(f"\n\n统计信息:\n")
        f.write(f"SMPLX关节范围 (前25个):\n")
        f.write(f"  X: [{smplx_joints[:25, 0].min():.4f}, {smplx_joints[:25, 0].max():.4f}]\n")
        f.write(f"  Y: [{smplx_joints[:25, 1].min():.4f}, {smplx_joints[:25, 1].max():.4f}]\n")
        f.write(f"  Z: [{smplx_joints[:25, 2].min():.4f}, {smplx_joints[:25, 2].max():.4f}]\n")
        f.write(f"\nMo2Cap2关节范围:\n")
        f.write(f"  X: [{mo2cap2_joints[:, 0].min():.4f}, {mo2cap2_joints[:, 0].max():.4f}]\n")
        f.write(f"  Y: [{mo2cap2_joints[:, 1].min():.4f}, {mo2cap2_joints[:, 1].max():.4f}]\n")
        f.write(f"  Z: [{mo2cap2_joints[:, 2].min():.4f}, {mo2cap2_joints[:, 2].max():.4f}]\n")
    
    print(f"      💾 保存坐标文件: {coord_file}")
    
    # 打印到终端
    print(f"\n      📊 SMPLX关节坐标 (前25个, Frame {frame_idx}):")
    print(f"      {'ID':<4} {'Name':<20} {'X':>10} {'Y':>10} {'Z':>10}")
    print(f"      {'-'*50}")
    for i in range(min(25, len(smplx_joints))):
        name = smplx_joint_names_subset[i] if i < len(smplx_joint_names_subset) else f"joint_{i}"
        x, y, z = smplx_joints[i]
        print(f"      {i:<4} {name:<20} {x:10.4f} {y:10.4f} {z:10.4f}")
    
    print(f"\n      📊 Mo2Cap2关节坐标 (Frame {frame_idx}):")
    print(f"      {'ID':<4} {'Name':<20} {'X':>10} {'Y':>10} {'Z':>10}")
    print(f"      {'-'*50}")
    for i, name in enumerate(joint_names):
        x, y, z = mo2cap2_joints[i]
        print(f"      {i:<4} {name:<20} {x:10.4f} {y:10.4f} {z:10.4f}")
    
    print(f"\n      ✅ 帧 {frame_idx} 处理完成！")


def main():
    parser = argparse.ArgumentParser(description='批量可视化验证帧的SMPLX FK结果')
    parser.add_argument('--seq_dir', required=True,
                       help='序列目录路径 (如 verification_samples/seq_000057)')
    parser.add_argument('--seq_id', required=True,
                       help='序列ID (如 000057)')
    parser.add_argument('--smplx_model_dir', default='human_models/smplx',
                       help='SMPLX模型目录')
    parser.add_argument('--output_dir', default=None,
                       help='输出目录 (默认为seq_dir/visualizations)')
    parser.add_argument('--cpu', action='store_true',
                       help='使用CPU')
    
    args = parser.parse_args()
    
    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = os.path.join(args.seq_dir, 'visualizations')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("🔬 批量可视化验证帧 - SMPLX FK检查")
    print("=" * 80)
    print(f"序列目录: {args.seq_dir}")
    print(f"序列ID: {args.seq_id}")
    print(f"输出目录: {args.output_dir}")
    
    # 1. 解析FRAMES.txt
    frames_txt = os.path.join(args.seq_dir, 'FRAMES.txt')
    if not os.path.exists(frames_txt):
        print(f"❌ 错误: 找不到 {frames_txt}")
        return
    
    frames = parse_frames_txt(frames_txt)
    print(f"\n📋 找到 {len(frames)} 个验证帧:")
    for frame_info in frames:
        print(f"   - 帧 {frame_info['frame_idx']:04d}")
    
    # 2. 加载SMPLX模型
    print(f"\n🤖 加载SMPLX模型...")
    device = 'cuda' if not args.cpu else 'cpu'
    print(f"   Device: {device}")
    
    # 读取gender
    npz_path = os.path.join(args.seq_dir, f'seq_{args.seq_id}.npz')
    npz_data = np.load(npz_path, allow_pickle=True)
    gender = npz_data['gender'].item() if isinstance(npz_data['gender'], np.ndarray) else npz_data['gender']
    print(f"   Gender: {gender}")
    
    smplx_model = load_smplx_model(args.smplx_model_dir, gender=gender, device=device)
    print(f"   ✅ SMPLX模型加载完成")
    
    # 3. 批量处理每一帧
    print(f"\n🎬 开始批量处理...")
    for frame_info in frames:
        try:
            visualize_single_frame(
                args.seq_dir, args.seq_id, frame_info,
                smplx_model, args.output_dir, device
            )
        except Exception as e:
            print(f"   ❌ 处理帧 {frame_info['frame_idx']} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "=" * 80)
    print(f"✅ 批量可视化完成！")
    print(f"📂 所有结果保存在: {args.output_dir}")
    print("\n� 每帧生成的文件:")
    print("   ├── comparison_2d_frame_XXXX.png           # 2D投影对比（POV+3rd × SMPLX+Mo2Cap2）")
    print("   ├── smplx_3d_frame_XXXX.png                # SMPLX 3D骨架静态图（前25关节）")
    print("   ├── smplx_3d_interactive_frame_XXXX.html   # SMPLX 3D交互式（可拖动旋转）")
    print("   ├── mo2cap2_3d_frame_XXXX.png              # Mo2Cap2 3D骨架静态图（15关节）")
    print("   └── mo2cap2_3d_interactive_frame_XXXX.html # Mo2Cap2 3D交互式（可拖动旋转）")
    print("\n💡 检查要点:")
    print("   1️⃣ SMPLX FK验证 (优先检查):")
    print("      - 打开 smplx_3d_interactive_frame_XXXX.html")
    print("      - 检查前25个SMPLX关节是否解剖学合理")
    print("      - 验证Y轴高度: head>neck>spine>hip>knee>ankle>foot")
    print("      - 检查左右对称性: left/right关节X坐标符号相反")
    print("      - 确认无反关节: 肘部、膝盖弯曲方向自然")
    print("   2️⃣ Mo2Cap2映射验证 (SMPLX正确后检查):")
    print("      - 打开 mo2cap2_3d_interactive_frame_XXXX.html")
    print("      - 确认15个关节提取正确")
    print("      - 对比Mo2Cap2与SMPLX对应关节位置是否一致")
    print("   3️⃣ 2D投影验证:")
    print("      - 查看 comparison_2d_frame_XXXX.png")
    print("      - POV和3rd视角的投影是否都合理")
    print("      - 双视角是否显示同一姿态")
    print("=" * 80)


if __name__ == '__main__':
    main()
