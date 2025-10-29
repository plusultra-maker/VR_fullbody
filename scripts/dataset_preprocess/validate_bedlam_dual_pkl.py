"""
验证BEDLAM Dual PKL数据集

功能：
1. 从PKL中随机采样帧
2. 展示POV和3rd双视角图片
3. 可视化3D关节位置（Mo2Cap2和RenderPeople）
4. 在3rd图片上可视化bbox范围（原始检测结果 + 处理后的bbox）
5. 检查数据一致性和合理性
"""

import os
import sys
import pickle
import random
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import visualization functions
from test_joint_mapping import (
    get_mo2cap2_skeleton,
    visualize_joints_on_image,
    visualize_3d_skeleton,
    visualize_3d_skeleton_interactive
)

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def load_pkl_dataset(pkl_path):
    """加载PKL数据集"""
    print(f"📦 加载PKL数据集: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"   数据项数量: {len(data['data_list'])}")
    return data


def visualize_bbox_on_image(img, bbox, bbox_raw=None, title="Bbox Visualization"):
    """
    在图片上可视化bbox
    
    Args:
        img: 图片 (RGB)
        bbox: 处理后的bbox [x, y, w, h] (XYWH格式)
        bbox_raw: 原始检测bbox [x1, y1, x2, y2, score] (XYXY格式)
        title: 标题
    
    Returns:
        img_with_bbox: 带bbox的图片
    """
    img_copy = img.copy()
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(img_copy)
    
    # 绘制处理后的bbox (绿色粗线)
    if bbox is not None:
        x, y, w, h = bbox
        rect_processed = patches.Rectangle(
            (x, y), w, h,
            linewidth=3,
            edgecolor='lime',
            facecolor='none',
            label=f'Processed bbox\n(x={x:.1f}, y={y:.1f}, w={w:.1f}, h={h:.1f})'
        )
        ax.add_patch(rect_processed)
    
    # 绘制原始检测bbox (红色虚线)
    if bbox_raw is not None:
        x1, y1, x2, y2, score = bbox_raw
        w_raw = x2 - x1
        h_raw = y2 - y1
        rect_raw = patches.Rectangle(
            (x1, y1), w_raw, h_raw,
            linewidth=2,
            edgecolor='red',
            facecolor='none',
            linestyle='--',
            label=f'Raw detection\n(score={score:.3f})'
        )
        ax.add_patch(rect_raw)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.axis('off')
    
    # 转换为numpy数组
    fig.canvas.draw()
    img_with_bbox = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_with_bbox = img_with_bbox.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    
    return img_with_bbox


def visualize_dual_sample(sample, sample_idx, output_dir, pov_img_dir, third_img_dir):
    """
    可视化单个双视角样本
    
    Args:
        sample: PKL中的单个数据项
        sample_idx: 样本索引
        output_dir: 输出目录
        pov_img_dir: POV图片基础目录
        third_img_dir: 3rd图片基础目录
    """
    print(f"\n{'='*60}")
    print(f"📸 样本 {sample_idx}")
    print(f"{'='*60}")
    
    # 1. 提取数据
    pov_img_path_rel = sample['pov_img_path']
    third_img_path_rel = sample['3rd_img_path']
    bbox_3rd = sample.get('bbox_3rd', None)  # 处理后的bbox [x, y, w, h]
    bbox_3rd_raw = sample.get('bbox_3rd_raw', None)  # 原始检测 [x1, y1, x2, y2, score]
    bbox_quality = sample.get('bbox_quality', None)
    mo2cap2_joints = sample['mo2cap2_local_joints']  # (15, 3)
    renderpeople_joints = sample['renderpeople_local_joints']  # (55, 3)
    smplx_params = sample['smplx_params']
    
    print(f"   POV图片: {pov_img_path_rel}")
    print(f"   3rd图片: {third_img_path_rel}")
    print(f"   Mo2Cap2关节数: {mo2cap2_joints.shape[0]}")
    print(f"   RenderPeople关节数: {renderpeople_joints.shape[0]}")
    
    if bbox_3rd is not None:
        print(f"   Bbox (processed): {bbox_3rd}")
    if bbox_3rd_raw is not None:
        print(f"   Bbox (raw): x1={bbox_3rd_raw[0]:.1f}, y1={bbox_3rd_raw[1]:.1f}, x2={bbox_3rd_raw[2]:.1f}, y2={bbox_3rd_raw[3]:.1f}, score={bbox_3rd_raw[4]:.3f}")
    if bbox_quality is not None:
        print(f"   Bbox质量: {bbox_quality:.3f}")
    
    # 2. 打印SMPLX参数
    print(f"\n   📊 SMPLX参数:")
    print(f"      Global_orient: {smplx_params['global_orient']}")
    print(f"      Transl: {smplx_params['transl']}")
    print(f"      Body_pose (前10维): {smplx_params['body_pose'][:10]}")
    print(f"      Betas (前5维): {smplx_params['betas'][:5]}")
    
    # 验证body_pose不是global_orient
    if np.allclose(smplx_params['body_pose'][:3], smplx_params['global_orient']):
        print(f"      ⚠️ WARNING: body_pose前3维与global_orient相同!")
    else:
        print(f"      ✅ body_pose与global_orient不同 (验证通过)")
    
    # 3. 加载图片
    pov_img_path_full = os.path.join(pov_img_dir, pov_img_path_rel)
    third_img_path_full = os.path.join(third_img_dir, third_img_path_rel)
    
    if not os.path.exists(pov_img_path_full):
        print(f"   ⚠️ 警告: POV图片不存在 {pov_img_path_full}")
        return
    if not os.path.exists(third_img_path_full):
        print(f"   ⚠️ 警告: 3rd图片不存在 {third_img_path_full}")
        return
    
    pov_img = cv2.imread(pov_img_path_full)
    third_img = cv2.imread(third_img_path_full)
    
    if pov_img is None:
        print(f"   ❌ 无法读取POV图片: {pov_img_path_full}")
        return
    if third_img is None:
        print(f"   ❌ 无法读取3rd图片: {third_img_path_full}")
        return
    
    pov_img_rgb = cv2.cvtColor(pov_img, cv2.COLOR_BGR2RGB)
    third_img_rgb = cv2.cvtColor(third_img, cv2.COLOR_BGR2RGB)
    
    print(f"   POV图片尺寸: {pov_img.shape}")
    print(f"   3rd图片尺寸: {third_img.shape}")
    
    # 4. 获取Mo2Cap2骨架连接
    connections, joint_names = get_mo2cap2_skeleton()
    
    # 5. 创建输出子目录
    sample_output_dir = os.path.join(output_dir, f'dual_sample_{sample_idx:05d}')
    os.makedirs(sample_output_dir, exist_ok=True)
    
    # 6. 保存原始图片
    print(f"\n   🎨 生成可视化...")
    output_pov_orig = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_pov_original.png')
    output_3rd_orig = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_3rd_original.png')
    cv2.imwrite(output_pov_orig, pov_img)
    cv2.imwrite(output_3rd_orig, third_img)
    print(f"      💾 保存POV原图: {output_pov_orig}")
    print(f"      💾 保存3rd原图: {output_3rd_orig}")
    
    # 7. 可视化3rd图片的bbox
    if bbox_3rd is not None or bbox_3rd_raw is not None:
        img_with_bbox = visualize_bbox_on_image(
            third_img_rgb,
            bbox_3rd,
            bbox_3rd_raw,
            f"Sample {sample_idx} - 3rd View Bbox Visualization"
        )
        output_bbox = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_3rd_bbox.png')
        plt.imsave(output_bbox, img_with_bbox)
        print(f"      💾 保存Bbox可视化: {output_bbox}")
    
    # 8. 可视化POV上的Mo2Cap2关节 (2D投影)
    img_pov_joints = visualize_joints_on_image(
        pov_img_rgb, mo2cap2_joints,
        f"Sample {sample_idx} - POV - Mo2Cap2 Joints (15)",
        connections=connections,
        joint_names=joint_names
    )
    output_pov_2d = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_pov_2d.png')
    plt.figure(figsize=(12, 12))
    plt.imshow(img_pov_joints)
    plt.axis('off')
    plt.title(f"Sample {sample_idx} - POV 2D Projection", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_pov_2d, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      💾 保存POV 2D投影: {output_pov_2d}")
    
    # 9. 可视化3rd上的Mo2Cap2关节 (2D投影)
    img_3rd_joints = visualize_joints_on_image(
        third_img_rgb, mo2cap2_joints,
        f"Sample {sample_idx} - 3rd View - Mo2Cap2 Joints (15)",
        connections=connections,
        joint_names=joint_names
    )
    output_3rd_2d = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_3rd_2d.png')
    plt.figure(figsize=(12, 12))
    plt.imshow(img_3rd_joints)
    plt.axis('off')
    plt.title(f"Sample {sample_idx} - 3rd View 2D Projection", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_3rd_2d, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      💾 保存3rd 2D投影: {output_3rd_2d}")
    
    # 10. 可视化Mo2Cap2 3D骨架 (静态)
    fig_3d = visualize_3d_skeleton(
        mo2cap2_joints, connections, joint_names,
        f"Sample {sample_idx} - Mo2Cap2 3D Skeleton"
    )
    output_3d = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_mo2cap2_3d.png')
    fig_3d.savefig(output_3d, dpi=150, bbox_inches='tight')
    plt.close(fig_3d)
    print(f"      💾 保存Mo2Cap2 3D静态图: {output_3d}")
    
    # 11. 可视化Mo2Cap2 3D骨架 (交互式)
    output_html = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_mo2cap2_3d_interactive.html')
    visualize_3d_skeleton_interactive(
        mo2cap2_joints, connections, joint_names,
        f"Sample {sample_idx} - Mo2Cap2 3D Skeleton (Interactive)",
        output_html
    )
    
    # 12. 可视化RenderPeople关节 (前25个)
    renderpeople_joint_names_subset = [
        'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee',
        'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
        'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar',
        'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'jaw', 'left_eye', 'right_eye'
    ]
    
    renderpeople_connections = [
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
    
    # 静态3D RenderPeople骨架
    fig_3d_rp = visualize_3d_skeleton(
        renderpeople_joints[:25], renderpeople_connections,
        renderpeople_joint_names_subset,
        f"Sample {sample_idx} - RenderPeople 3D Skeleton (first 25 joints)"
    )
    output_3d_rp = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_renderpeople_3d.png')
    fig_3d_rp.savefig(output_3d_rp, dpi=150, bbox_inches='tight')
    plt.close(fig_3d_rp)
    print(f"      💾 保存RenderPeople 3D静态图: {output_3d_rp}")
    
    # 交互式3D RenderPeople骨架
    output_html_rp = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_renderpeople_3d_interactive.html')
    visualize_3d_skeleton_interactive(
        renderpeople_joints[:25], renderpeople_connections,
        renderpeople_joint_names_subset,
        f"Sample {sample_idx} - RenderPeople 3D Skeleton (Interactive)",
        output_html_rp
    )
    
    # 13. 保存坐标文件
    coord_file = os.path.join(sample_output_dir, f'dual_sample_{sample_idx:05d}_coordinates.txt')
    with open(coord_file, 'w', encoding='utf-8') as f:
        f.write(f"=" * 80 + "\n")
        f.write(f"双视角样本 {sample_idx} - 数据详情\n")
        f.write(f"=" * 80 + "\n\n")
        
        f.write(f"图片路径:\n")
        f.write(f"  POV: {pov_img_path_rel}\n")
        f.write(f"  3rd: {third_img_path_rel}\n\n")
        
        f.write(f"Bbox信息:\n")
        if bbox_3rd is not None:
            f.write(f"  Processed bbox (XYWH): x={bbox_3rd[0]:.1f}, y={bbox_3rd[1]:.1f}, w={bbox_3rd[2]:.1f}, h={bbox_3rd[3]:.1f}\n")
        if bbox_3rd_raw is not None:
            f.write(f"  Raw detection (XYXY): x1={bbox_3rd_raw[0]:.1f}, y1={bbox_3rd_raw[1]:.1f}, x2={bbox_3rd_raw[2]:.1f}, y2={bbox_3rd_raw[3]:.1f}, score={bbox_3rd_raw[4]:.3f}\n")
        if bbox_quality is not None:
            f.write(f"  Bbox质量评分: {bbox_quality:.3f}\n")
        f.write(f"\n")
        
        f.write(f"SMPLX参数:\n")
        f.write(f"  Global_orient: {smplx_params['global_orient']}\n")
        f.write(f"  Transl: {smplx_params['transl']}\n")
        f.write(f"  Body_pose (前10维): {smplx_params['body_pose'][:10]}\n")
        f.write(f"  Betas (前5维): {smplx_params['betas'][:5]}\n")
        f.write(f"\n")
        
        f.write(f"Mo2Cap2关节坐标 (15个):\n")
        f.write(f"{'ID':<4} {'Name':<20} {'X':>12} {'Y':>12} {'Z':>12}\n")
        f.write(f"{'-'*60}\n")
        for i, name in enumerate(joint_names):
            x, y, z = mo2cap2_joints[i]
            f.write(f"{i:<4} {name:<20} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        
        f.write(f"\n\nRenderPeople关节坐标 (前25个):\n")
        f.write(f"{'ID':<4} {'Name':<20} {'X':>12} {'Y':>12} {'Z':>12}\n")
        f.write(f"{'-'*60}\n")
        for i in range(min(25, len(renderpeople_joints))):
            name = renderpeople_joint_names_subset[i] if i < len(renderpeople_joint_names_subset) else f"joint_{i}"
            x, y, z = renderpeople_joints[i]
            f.write(f"{i:<4} {name:<20} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        
        f.write(f"\n\n统计信息:\n")
        f.write(f"Mo2Cap2关节范围:\n")
        f.write(f"  X: [{mo2cap2_joints[:, 0].min():.4f}, {mo2cap2_joints[:, 0].max():.4f}]\n")
        f.write(f"  Y: [{mo2cap2_joints[:, 1].min():.4f}, {mo2cap2_joints[:, 1].max():.4f}]\n")
        f.write(f"  Z: [{mo2cap2_joints[:, 2].min():.4f}, {mo2cap2_joints[:, 2].max():.4f}]\n")
        f.write(f"\nRenderPeople关节范围 (前25个):\n")
        f.write(f"  X: [{renderpeople_joints[:25, 0].min():.4f}, {renderpeople_joints[:25, 0].max():.4f}]\n")
        f.write(f"  Y: [{renderpeople_joints[:25, 1].min():.4f}, {renderpeople_joints[:25, 1].max():.4f}]\n")
        f.write(f"  Z: [{renderpeople_joints[:25, 2].min():.4f}, {renderpeople_joints[:25, 2].max():.4f}]\n")
    
    print(f"      💾 保存坐标文件: {coord_file}")
    
    # 14. 打印到终端
    print(f"\n      📊 Mo2Cap2关节坐标 (样本 {sample_idx}):")
    print(f"      {'ID':<4} {'Name':<20} {'X':>10} {'Y':>10} {'Z':>10}")
    print(f"      {'-'*50}")
    for i, name in enumerate(joint_names):
        x, y, z = mo2cap2_joints[i]
        print(f"      {i:<4} {name:<20} {x:10.4f} {y:10.4f} {z:10.4f}")
    
    print(f"\n      ✅ 样本 {sample_idx} 处理完成！")


def main():
    parser = argparse.ArgumentParser(description='验证BEDLAM Dual PKL数据集')
    parser.add_argument('--pkl_path', required=True,
                       help='PKL数据集路径')
    parser.add_argument('--pov_img_dir', required=True,
                       help='POV图片基础目录')
    parser.add_argument('--third_img_dir', required=True,
                       help='3rd图片基础目录')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='随机采样数量 (默认10)')
    parser.add_argument('--output_dir', default='dual_pkl_validation_samples',
                       help='输出目录')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 80)
    print("🔬 BEDLAM Dual PKL数据集验证 - 随机采样可视化")
    print("=" * 80)
    print(f"PKL路径: {args.pkl_path}")
    print(f"POV图片目录: {args.pov_img_dir}")
    print(f"3rd图片目录: {args.third_img_dir}")
    print(f"采样数量: {args.num_samples}")
    print(f"输出目录: {args.output_dir}")
    print(f"随机种子: {args.seed}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. 加载PKL数据集
    data = load_pkl_dataset(args.pkl_path)
    data_list = data['data_list']
    total_samples = len(data_list)
    
    # 2. 随机采样
    if args.num_samples > total_samples:
        print(f"\n⚠️ 采样数量 ({args.num_samples}) 大于总样本数 ({total_samples})")
        print(f"   将采样所有 {total_samples} 个样本")
        sample_indices = list(range(total_samples))
    else:
        sample_indices = random.sample(range(total_samples), args.num_samples)
        sample_indices.sort()
    
    print(f"\n📋 随机选择的样本索引: {sample_indices}")
    
    # 3. 批量处理
    print(f"\n🎬 开始批量处理...")
    success_count = 0
    error_count = 0
    
    for sample_idx in sample_indices:
        try:
            sample = data_list[sample_idx]
            visualize_dual_sample(
                sample, sample_idx,
                args.output_dir,
                args.pov_img_dir,
                args.third_img_dir
            )
            success_count += 1
        except Exception as e:
            print(f"\n   ❌ 处理样本 {sample_idx} 时出错: {e}")
            import traceback
            traceback.print_exc()
            error_count += 1
            continue
    
    # 4. 生成总结报告
    print("\n" + "=" * 80)
    print(f"✅ BEDLAM Dual PKL数据集验证完成！")
    print(f"📂 所有结果保存在: {args.output_dir}")
    print(f"\n📊 统计:")
    print(f"   成功: {success_count}/{len(sample_indices)}")
    print(f"   失败: {error_count}/{len(sample_indices)}")
    
    print("\n📁 每个样本生成的文件:")
    print("   ├── dual_sample_XXXXX_pov_original.png         # POV原始图片")
    print("   ├── dual_sample_XXXXX_3rd_original.png         # 3rd原始图片")
    print("   ├── dual_sample_XXXXX_3rd_bbox.png             # 3rd图片上的Bbox可视化")
    print("   ├── dual_sample_XXXXX_pov_2d.png               # POV上的Mo2Cap2 2D投影")
    print("   ├── dual_sample_XXXXX_3rd_2d.png               # 3rd上的Mo2Cap2 2D投影")
    print("   ├── dual_sample_XXXXX_mo2cap2_3d.png           # Mo2Cap2 3D静态图")
    print("   ├── dual_sample_XXXXX_mo2cap2_3d_interactive.html  # Mo2Cap2 3D交互式")
    print("   ├── dual_sample_XXXXX_renderpeople_3d.png      # RenderPeople 3D静态图")
    print("   ├── dual_sample_XXXXX_renderpeople_3d_interactive.html  # RenderPeople 3D交互式")
    print("   └── dual_sample_XXXXX_coordinates.txt          # 坐标数据")
    
    print("\n💡 验证要点:")
    print("   1️⃣ 检查原始图片:")
    print("      - POV和3rd是否是同一个动作的不同视角")
    print("      - 图片内容清晰可见")
    print("   2️⃣ 检查Bbox可视化 (_3rd_bbox.png):")
    print("      - 红色虚线: 原始检测结果")
    print("      - 绿色实线: 处理后的bbox (扩展+宽高比调整)")
    print("      - Bbox是否合理包围人物")
    print("      - 检测置信度是否足够高")
    print("   3️⃣ 检查2D投影:")
    print("      - POV和3rd视角的关节投影是否合理")
    print("      - 关节位置是否与人体对齐")
    print("   4️⃣ 检查3D骨架 (打开 _3d_interactive.html):")
    print("      - Mo2Cap2和RenderPeople骨架是否解剖学正确")
    print("      - 旋转视角检查是否有反关节或异常")
    print("   5️⃣ 检查坐标数据 (_coordinates.txt):")
    print("      - body_pose是否与global_orient不同 ✅")
    print("      - Y轴高度排序是否合理")
    print("      - Bbox质量评分是否合理")
    print("\n🎉 如果所有样本都通过验证，说明Dual数据集完全正确！")
    print("=" * 80)


if __name__ == '__main__':
    main()
