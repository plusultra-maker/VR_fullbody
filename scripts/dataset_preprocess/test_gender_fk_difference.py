#!/usr/bin/env python3
"""
测试SMPLX不同性别（male/female）对FK结果的影响

功能：
1. 从NPZ文件加载SMPLX参数
2. 使用相同的参数，分别用male和female模型进行FK
3. 计算两个模型输出的joints 3D position差异
4. 输出统计数据和可视化结果

测试样本：随机选取若干个NPZ文件进行测试
"""

import os
import sys
import numpy as np
import torch
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# SMPLX相关导入
import smplx


def load_smplx_model(smplx_model_dir, gender='neutral', device='cuda'):
    """加载SMPLX模型"""
    model = smplx.create(
        smplx_model_dir,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)
    return model


def smplx_forward_with_gender(smplx_model, smplx_params, device='cuda'):
    """
    使用SMPLX模型进行前向传播
    
    Args:
        smplx_model: SMPLX模型实例
        smplx_params: SMPLX参数字典
        device: 'cuda' 或 'cpu'
    
    Returns:
        joints: (127, 3) 关节位置
        vertices: (10475, 3) 顶点位置
    """
    # 准备输入
    batch_size = 1
    
    # Beta (shape)
    betas = torch.zeros(batch_size, 10, dtype=torch.float32, device=device)
    if 'betas' in smplx_params:
        betas_np = smplx_params['betas'].flatten()[:10]
        betas[0, :len(betas_np)] = torch.from_numpy(betas_np).float()
    
    # Global orientation
    global_orient = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
    if 'global_orient' in smplx_params:
        global_orient_np = smplx_params['global_orient'].flatten()[:3]
        global_orient[0] = torch.from_numpy(global_orient_np).float()
    
    # Body pose
    body_pose = torch.zeros(batch_size, 63, dtype=torch.float32, device=device)
    if 'body_pose' in smplx_params:
        body_pose_np = smplx_params['body_pose'].flatten()[:63]
        body_pose[0] = torch.from_numpy(body_pose_np).float()
    
    # Hand pose
    left_hand_pose = torch.zeros(batch_size, 45, dtype=torch.float32, device=device)
    right_hand_pose = torch.zeros(batch_size, 45, dtype=torch.float32, device=device)
    if 'left_hand_pose' in smplx_params:
        left_hand_np = smplx_params['left_hand_pose'].flatten()[:45]
        left_hand_pose[0] = torch.from_numpy(left_hand_np).float()
    if 'right_hand_pose' in smplx_params:
        right_hand_np = smplx_params['right_hand_pose'].flatten()[:45]
        right_hand_pose[0] = torch.from_numpy(right_hand_np).float()
    
    # Transl设为0（因为我们关注pelvis-local的joints）
    transl = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
    
    # 前向传播
    output = smplx_model(
        betas=betas,
        global_orient=global_orient,
        body_pose=body_pose,
        left_hand_pose=left_hand_pose,
        right_hand_pose=right_hand_pose,
        transl=transl,
        return_verts=True
    )
    
    # 获取关节和顶点
    joints = output.joints[0].detach().cpu().numpy()  # (127, 3)
    vertices = output.vertices[0].detach().cpu().numpy()  # (10475, 3)
    
    # 转换为pelvis-local坐标
    pelvis_pos = joints[0]
    joints_local = joints - pelvis_pos
    vertices_local = vertices - pelvis_pos
    
    return joints_local, vertices_local


def compute_joint_differences(joints_male, joints_female):
    """
    计算两个模型输出的关节位置差异
    
    Returns:
        diff: (127, 3) 每个关节的位置差异向量
        distances: (127,) 每个关节的欧氏距离
        stats: 统计信息字典
    """
    diff = joints_male - joints_female  # (127, 3)
    distances = np.linalg.norm(diff, axis=1)  # (127,)
    
    stats = {
        'mean_distance': float(np.mean(distances)),
        'std_distance': float(np.std(distances)),
        'max_distance': float(np.max(distances)),
        'min_distance': float(np.min(distances)),
        'median_distance': float(np.median(distances)),
        'mean_diff_x': float(np.mean(np.abs(diff[:, 0]))),
        'mean_diff_y': float(np.mean(np.abs(diff[:, 1]))),
        'mean_diff_z': float(np.mean(np.abs(diff[:, 2]))),
    }
    
    return diff, distances, stats


def visualize_joint_differences(distances, output_path, sample_name=''):
    """
    可视化关节位置差异
    
    Args:
        distances: (127,) 每个关节的距离差异
        output_path: 输出图片路径
        sample_name: 样本名称
    """
    # SMPLX关节名称映射（简化版）
    joint_groups = {
        'Body (0-24)': list(range(0, 25)),
        'Left Hand (25-39)': list(range(25, 40)),
        'Right Hand (40-54)': list(range(40, 55)),
        'Face (55-126)': list(range(55, 127))
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Joint Position Differences: Male vs Female\n{sample_name}', fontsize=14)
    
    # 1. 所有关节的距离差异柱状图
    ax = axes[0, 0]
    ax.bar(range(len(distances)), distances * 1000, alpha=0.7)  # 转换为mm
    ax.set_xlabel('Joint Index')
    ax.set_ylabel('Distance Difference (mm)')
    ax.set_title('All Joints Distance Differences')
    ax.grid(True, alpha=0.3)
    
    # 添加统计线
    mean_dist = np.mean(distances) * 1000
    ax.axhline(y=mean_dist, color='r', linestyle='--', label=f'Mean: {mean_dist:.2f}mm')
    ax.legend()
    
    # 2. 分组统计
    ax = axes[0, 1]
    group_means = []
    group_stds = []
    group_labels = []
    
    for group_name, indices in joint_groups.items():
        group_dist = distances[indices] * 1000
        group_means.append(np.mean(group_dist))
        group_stds.append(np.std(group_dist))
        group_labels.append(group_name)
    
    x_pos = np.arange(len(group_labels))
    ax.bar(x_pos, group_means, yerr=group_stds, alpha=0.7, capsize=5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(group_labels, rotation=15, ha='right')
    ax.set_ylabel('Mean Distance Difference (mm)')
    ax.set_title('Distance Differences by Joint Group')
    ax.grid(True, alpha=0.3)
    
    # 3. 距离分布直方图
    ax = axes[1, 0]
    ax.hist(distances * 1000, bins=30, alpha=0.7, edgecolor='black')
    ax.set_xlabel('Distance Difference (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Distance Differences')
    ax.axvline(x=mean_dist, color='r', linestyle='--', label=f'Mean: {mean_dist:.2f}mm')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Body关节详细视图
    ax = axes[1, 1]
    body_indices = list(range(0, 25))
    body_distances = distances[body_indices] * 1000
    
    # Body关节名称（简化）
    body_names = [
        'Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2', 'L_Ankle', 'R_Ankle',
        'Spine3', 'L_Foot', 'R_Foot', 'Neck', 'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder',
        'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand', 'Jaw'
    ]
    
    ax.barh(range(len(body_distances)), body_distances, alpha=0.7)
    ax.set_yticks(range(len(body_names)))
    ax.set_yticklabels(body_names, fontsize=8)
    ax.set_xlabel('Distance Difference (mm)')
    ax.set_title('Body Joints (0-24) Distance Differences')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization saved: {output_path}")


def test_single_sample(npz_path, smplx_male, smplx_female, device='cuda'):
    """
    测试单个样本
    
    Returns:
        results: 包含统计信息的字典
    """
    # 加载NPZ
    data = np.load(npz_path, allow_pickle=True)
    
    # 提取SMPLX参数
    smplx_params = {
        'betas': data.get('betas', np.zeros(10)),
        'global_orient': data.get('global_orient', np.zeros(3)),
        'body_pose': data.get('body_pose', np.zeros(63)),
        'left_hand_pose': data.get('left_hand_pose', np.zeros(45)),
        'right_hand_pose': data.get('right_hand_pose', np.zeros(45)),
    }
    
    # Male FK
    joints_male, vertices_male = smplx_forward_with_gender(smplx_male, smplx_params, device)
    
    # Female FK
    joints_female, vertices_female = smplx_forward_with_gender(smplx_female, smplx_params, device)
    
    # 计算差异
    diff, distances, stats = compute_joint_differences(joints_male, joints_female)
    
    results = {
        'npz_path': str(npz_path),
        'stats': stats,
        'joints_male': joints_male,
        'joints_female': joints_female,
        'distances': distances,
        'diff': diff
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Test SMPLX gender FK differences')
    parser.add_argument('--smplx_dir', type=str, 
                        default='/home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz',
                        help='SMPLX NPZ directory')
    parser.add_argument('--smplx_model_dir', type=str,
                        default='/home/boyang_intern/VR_fullbody/human_models',
                        help='SMPLX model directory')
    parser.add_argument('--output_dir', type=str,
                        default='/home/boyang_intern/VR_fullbody/data/gender_fk_test',
                        help='Output directory')
    parser.add_argument('--num_samples', type=int, default=50,
                        help='Number of samples to test')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(exist_ok=True)
    
    print("=" * 80)
    print("SMPLX Gender FK Difference Test")
    print("=" * 80)
    print(f"SMPLX Directory: {args.smplx_dir}")
    print(f"SMPLX Model Directory: {args.smplx_model_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Number of Samples: {args.num_samples}")
    print(f"Device: {args.device}")
    print("=" * 80)
    
    # 加载SMPLX模型
    print("\nLoading SMPLX models...")
    smplx_male = load_smplx_model(args.smplx_model_dir, gender='male', device=args.device)
    smplx_female = load_smplx_model(args.smplx_model_dir, gender='female', device=args.device)
    print("  Male model loaded")
    print("  Female model loaded")
    
    # 扫描NPZ文件
    print(f"\nScanning NPZ files in {args.smplx_dir}...")
    npz_files = list(Path(args.smplx_dir).glob('*.npz'))
    print(f"  Found {len(npz_files)} NPZ files")
    
    # 随机选择样本
    np.random.seed(args.random_seed)
    if len(npz_files) > args.num_samples:
        npz_files = np.random.choice(npz_files, args.num_samples, replace=False)
    
    print(f"  Testing {len(npz_files)} samples")
    
    # 测试所有样本
    all_results = []
    all_stats = []
    
    print("\nProcessing samples...")
    for npz_path in tqdm(npz_files, desc="Testing"):
        try:
            results = test_single_sample(npz_path, smplx_male, smplx_female, args.device)
            all_results.append(results)
            all_stats.append(results['stats'])
            
            # 可视化前10个样本
            if len(all_results) <= 10:
                sample_name = Path(npz_path).stem
                vis_path = vis_dir / f'{sample_name}_diff.png'
                visualize_joint_differences(results['distances'], vis_path, sample_name)
        
        except Exception as e:
            print(f"\n  Error processing {npz_path.name}: {e}")
            continue
    
    print(f"\nSuccessfully processed {len(all_results)} samples")
    
    # 汇总统计
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    # 计算所有样本的统计
    all_mean_distances = [s['mean_distance'] for s in all_stats]
    all_max_distances = [s['max_distance'] for s in all_stats]
    all_std_distances = [s['std_distance'] for s in all_stats]
    
    summary = {
        'num_samples': len(all_results),
        'overall_mean_distance_m': float(np.mean(all_mean_distances)),
        'overall_mean_distance_mm': float(np.mean(all_mean_distances) * 1000),
        'overall_std_distance_m': float(np.std(all_mean_distances)),
        'overall_std_distance_mm': float(np.std(all_mean_distances) * 1000),
        'max_mean_distance_m': float(np.max(all_mean_distances)),
        'max_mean_distance_mm': float(np.max(all_mean_distances) * 1000),
        'min_mean_distance_m': float(np.min(all_mean_distances)),
        'min_mean_distance_mm': float(np.min(all_mean_distances) * 1000),
        'overall_max_single_joint_distance_m': float(np.max(all_max_distances)),
        'overall_max_single_joint_distance_mm': float(np.max(all_max_distances) * 1000),
    }
    
    print(f"\nNumber of Samples: {summary['num_samples']}")
    print(f"\nMean Joint Distance (averaged across all samples):")
    print(f"  {summary['overall_mean_distance_mm']:.2f} mm ± {summary['overall_std_distance_mm']:.2f} mm")
    print(f"  Range: [{summary['min_mean_distance_mm']:.2f}, {summary['max_mean_distance_mm']:.2f}] mm")
    print(f"\nMaximum Single Joint Distance (across all samples and joints):")
    print(f"  {summary['overall_max_single_joint_distance_mm']:.2f} mm")
    
    # 计算各个轴向的差异
    all_diff_x = [s['mean_diff_x'] for s in all_stats]
    all_diff_y = [s['mean_diff_y'] for s in all_stats]
    all_diff_z = [s['mean_diff_z'] for s in all_stats]
    
    print(f"\nMean Absolute Differences by Axis:")
    print(f"  X: {np.mean(all_diff_x) * 1000:.2f} mm")
    print(f"  Y: {np.mean(all_diff_y) * 1000:.2f} mm")
    print(f"  Z: {np.mean(all_diff_z) * 1000:.2f} mm")
    
    # 保存结果
    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")
    
    # 创建汇总可视化
    print("\nCreating summary visualizations...")
    
    # 1. 所有样本的平均距离分布
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Gender FK Difference Summary (All Samples)', fontsize=14)
    
    # 样本均值分布
    ax = axes[0, 0]
    ax.hist(np.array(all_mean_distances) * 1000, bins=30, alpha=0.7, edgecolor='black')
    ax.set_xlabel('Mean Distance per Sample (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Distribution of Mean Distances\n(Mean: {summary["overall_mean_distance_mm"]:.2f}mm)')
    ax.axvline(x=summary['overall_mean_distance_mm'], color='r', linestyle='--')
    ax.grid(True, alpha=0.3)
    
    # 样本最大距离分布
    ax = axes[0, 1]
    ax.hist(np.array(all_max_distances) * 1000, bins=30, alpha=0.7, edgecolor='black', color='orange')
    ax.set_xlabel('Max Distance per Sample (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Distribution of Max Distances\n(Overall Max: {summary["overall_max_single_joint_distance_mm"]:.2f}mm)')
    ax.grid(True, alpha=0.3)
    
    # 各轴向差异对比
    ax = axes[1, 0]
    axes_names = ['X', 'Y', 'Z']
    axes_means = [np.mean(all_diff_x) * 1000, np.mean(all_diff_y) * 1000, np.mean(all_diff_z) * 1000]
    axes_stds = [np.std(all_diff_x) * 1000, np.std(all_diff_y) * 1000, np.std(all_diff_z) * 1000]
    
    x_pos = np.arange(len(axes_names))
    ax.bar(x_pos, axes_means, yerr=axes_stds, alpha=0.7, capsize=5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(axes_names)
    ax.set_ylabel('Mean Absolute Difference (mm)')
    ax.set_title('Differences by Coordinate Axis')
    ax.grid(True, alpha=0.3)
    
    # 样本间变化趋势
    ax = axes[1, 1]
    sample_indices = range(len(all_mean_distances))
    ax.plot(sample_indices, np.array(all_mean_distances) * 1000, 'o-', alpha=0.6, label='Mean Distance')
    ax.fill_between(sample_indices, 
                     np.array(all_mean_distances) * 1000 - np.array(all_std_distances) * 1000,
                     np.array(all_mean_distances) * 1000 + np.array(all_std_distances) * 1000,
                     alpha=0.3)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Distance (mm)')
    ax.set_title('Distance Variation Across Samples')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    summary_vis_path = output_dir / 'summary_visualization.png'
    plt.savefig(summary_vis_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Summary visualization saved: {summary_vis_path}")
    
    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)
    
    # 判断影响程度
    mean_diff_mm = summary['overall_mean_distance_mm']
    max_diff_mm = summary['overall_max_single_joint_distance_mm']
    
    print(f"\n当相同的SMPLX参数（beta和pose）使用不同性别模型进行FK时：")
    print(f"  - 平均关节位置差异: {mean_diff_mm:.2f} mm")
    print(f"  - 最大关节位置差异: {max_diff_mm:.2f} mm")
    
    if mean_diff_mm < 5:
        impact_level = "很小"
        recommendation = "性别对FK结果的影响很小，可以使用neutral模型"
    elif mean_diff_mm < 10:
        impact_level = "较小"
        recommendation = "性别有一定影响，建议在精度要求高时区分性别"
    elif mean_diff_mm < 20:
        impact_level = "中等"
        recommendation = "性别有明显影响，建议在训练中使用正确的性别模型"
    else:
        impact_level = "较大"
        recommendation = "性别对FK结果影响显著，必须在训练中使用正确的性别模型"
    
    print(f"\n影响程度评估: {impact_level}")
    print(f"建议: {recommendation}")
    
    print("\n" + "=" * 80)
    print("Test completed!")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
