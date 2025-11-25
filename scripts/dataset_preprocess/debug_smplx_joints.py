#!/usr/bin/env python3
"""
调试脚本：检查SMPLX前向传播输出的joints维度和数值

目的：
1. 验证 output.joints 的确切维度（是否真的是 (127, 3)）
2. 保存实际的joints_3d数值到文件，方便查看
3. 检查joints的统计信息（范围、分布等）
"""

import os
import sys
import numpy as np
import torch
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

def load_smplx_model(smplx_model_dir, gender='neutral', device='cuda'):
    """加载SMPLX模型（启用extra_joints_regressor以获取完整手部关节）"""
    try:
        import smplx
    except ImportError:
        print("❌ Error: smplx library not found. Install with: pip install smplx")
        sys.exit(1)
    
    if smplx_model_dir.endswith('/smplx') or smplx_model_dir.endswith('\\smplx'):
        model_path = os.path.dirname(smplx_model_dir)
    else:
        model_path = smplx_model_dir
    
    # ⭐ 启用 extra_joints_regressor 以获取完整的21个手部关节
    model = smplx.create(
        model_path=model_path,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False,
        flat_hand_mean=True,
        use_hands=True,
        use_face=True,
    ).to(device)
    
    return model


def main():
    print("=" * 80)
    print("🔍 SMPLX Joints 维度调试脚本")
    print("=" * 80)
    
    # 路径配置（从 run_bedlam_dual_preprocess.sh 中获取）
    smplx_model_dir = "/home/boyang_intern/VR_fullbody/human_models"
    smplx_npz_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz"
    
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"📊 Using device: {device}")
    
    # 1. 加载SMPLX模型
    print("\n" + "-" * 80)
    print("📦 加载SMPLX模型...")
    print("-" * 80)
    
    # 尝试加载不同性别的模型
    models = {}
    for gender in ['neutral', 'male', 'female']:
        try:
            print(f"   Loading {gender} model...")
            models[gender] = load_smplx_model(smplx_model_dir, gender=gender, device=device)
            print(f"   ✅ {gender} model loaded successfully")
        except Exception as e:
            print(f"   ⚠️  Failed to load {gender} model: {e}")
    
    if len(models) == 0:
        print("❌ Error: No SMPLX models loaded")
        sys.exit(1)
    
    # 使用第一个成功加载的模型
    model_gender = list(models.keys())[0]
    smplx_model = models[model_gender]
    print(f"\n✅ Using {model_gender} model for testing")
    
    # 2. 加载一个示例NPZ文件
    print("\n" + "-" * 80)
    print("📂 加载示例SMPLX NPZ文件...")
    print("-" * 80)
    
    # 查找第一个可用的NPZ文件
    npz_files = sorted([f for f in os.listdir(smplx_npz_dir) if f.endswith('.npz')])
    
    if len(npz_files) == 0:
        print(f"❌ Error: No NPZ files found in {smplx_npz_dir}")
        sys.exit(1)
    
    # 加载第一个NPZ文件
    npz_path = os.path.join(smplx_npz_dir, npz_files[0])
    print(f"   Loading: {npz_files[0]}")
    
    try:
        npz_data = np.load(npz_path)
        print(f"   ✅ NPZ loaded successfully")
        print(f"   Keys in NPZ: {list(npz_data.keys())}")
    except Exception as e:
        print(f"❌ Error loading NPZ: {e}")
        sys.exit(1)
    
    # 3. 准备SMPLX参数
    print("\n" + "-" * 80)
    print("🔧 准备SMPLX参数...")
    print("-" * 80)
    
    # 提取第一帧的参数
    frame_idx = 0
    
    betas = npz_data['betas']  # (10,)
    poses = npz_data['poses'][frame_idx]  # (165,)
    global_ori = npz_data['global_ori'][frame_idx]  # (3,)
    trans = npz_data['trans'][frame_idx]  # (3,)
    gender = str(npz_data['gender'])
    
    print(f"   betas shape: {betas.shape}")
    print(f"   poses shape: {poses.shape}")
    print(f"   global_ori shape: {global_ori.shape}")
    print(f"   trans shape: {trans.shape}")
    print(f"   gender: {gender}")
    
    # 分解poses
    body_pose = poses[:63]  # (63,) = 21个关节 * 3
    left_hand_pose = poses[75:120]  # (45,) = 15个关节 * 3
    right_hand_pose = poses[120:165]  # (45,) = 15个关节 * 3
    jaw_pose = poses[63:66]  # (3,)
    leye_pose = poses[66:69]  # (3,)
    reye_pose = poses[69:72]  # (3,)
    
    print(f"   body_pose: {body_pose.shape}")
    print(f"   left_hand_pose: {left_hand_pose.shape}")
    print(f"   right_hand_pose: {right_hand_pose.shape}")
    print(f"   jaw_pose: {jaw_pose.shape}")
    print(f"   leye_pose: {leye_pose.shape}")
    print(f"   reye_pose: {reye_pose.shape}")
    
    # 4. SMPLX前向传播
    print("\n" + "-" * 80)
    print("🚀 SMPLX前向传播...")
    print("-" * 80)
    
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(device)
        return x
    
    # 前向传播（⭐ 添加 return_extra_joints=True）
    with torch.no_grad():
        output = smplx_model(
            body_pose=to_tensor(body_pose).reshape(1, -1),
            betas=to_tensor(betas).unsqueeze(0),
            global_orient=to_tensor(global_ori).reshape(1, -1),
            transl=to_tensor(trans).unsqueeze(0),
            jaw_pose=to_tensor(jaw_pose).reshape(1, -1),
            leye_pose=to_tensor(leye_pose).reshape(1, -1),
            reye_pose=to_tensor(reye_pose).reshape(1, -1),
            left_hand_pose=to_tensor(left_hand_pose).reshape(1, -1),
            right_hand_pose=to_tensor(right_hand_pose).reshape(1, -1),
            return_verts=False,
            return_full_pose=False,
            return_extra_joints=True,  # ⭐ 返回额外关节（完整21个手部关节）
        )
    
    # 5. 检查输出维度
    print("\n" + "-" * 80)
    print("📊 SMPLX输出分析")
    print("-" * 80)
    
    print(f"\n🔍 Output对象的属性:")
    for attr in dir(output):
        if not attr.startswith('_'):
            try:
                val = getattr(output, attr)
                if isinstance(val, torch.Tensor):
                    print(f"   {attr}: {val.shape}")
            except:
                pass
    
    # 提取joints
    joints_3d = output.joints[0].detach().cpu().numpy()
    
    print(f"\n✅ joints_3d 维度: {joints_3d.shape}")
    print(f"   数据类型: {joints_3d.dtype}")
    print(f"   数值范围: [{joints_3d.min():.4f}, {joints_3d.max():.4f}]")
    print(f"   均值: {joints_3d.mean():.4f}")
    print(f"   标准差: {joints_3d.std():.4f}")
    
    # 6. 保存joints数据
    print("\n" + "-" * 80)
    print("💾 保存joints数据...")
    print("-" * 80)
    
    output_dir = os.path.join(project_root, "debug_outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存为NPY格式
    npy_path = os.path.join(output_dir, "smplx_joints_3d.npy")
    np.save(npy_path, joints_3d)
    print(f"   ✅ Saved to: {npy_path}")
    
    # 保存为TXT格式（方便查看）
    txt_path = os.path.join(output_dir, "smplx_joints_3d.txt")
    with open(txt_path, 'w') as f:
        f.write(f"SMPLX Joints 3D Positions\n")
        f.write(f"=" * 80 + "\n")
        f.write(f"Shape: {joints_3d.shape}\n")
        f.write(f"Total joints: {joints_3d.shape[0]}\n")
        f.write(f"Coordinates per joint: {joints_3d.shape[1]}\n")
        f.write(f"\n")
        f.write(f"Data range: [{joints_3d.min():.4f}, {joints_3d.max():.4f}]\n")
        f.write(f"Mean: {joints_3d.mean():.4f}\n")
        f.write(f"Std: {joints_3d.std():.4f}\n")
        f.write(f"\n")
        f.write(f"=" * 80 + "\n")
        f.write(f"Joint Positions (index, x, y, z):\n")
        f.write(f"=" * 80 + "\n")
        
        for i in range(joints_3d.shape[0]):
            x, y, z = joints_3d[i]
            f.write(f"Joint {i:3d}: x={x:8.4f}, y={y:8.4f}, z={z:8.4f}\n")
    
    print(f"   ✅ Saved to: {txt_path}")
    
    # 7. 显示前10个关节的位置
    print("\n" + "-" * 80)
    print("📋 前10个关节的3D位置:")
    print("-" * 80)
    
    joint_names = [
        "pelvis", "left_hip", "right_hip", "spine1", "left_knee",
        "right_knee", "spine2", "left_ankle", "right_ankle", "spine3"
    ]
    
    for i in range(min(10, joints_3d.shape[0])):
        name = joint_names[i] if i < len(joint_names) else f"joint_{i}"
        x, y, z = joints_3d[i]
        print(f"   {i:2d}. {name:15s}: [{x:8.4f}, {y:8.4f}, {z:8.4f}]")
    
    # 8. 检查SMPLX关节定义
    print("\n" + "-" * 80)
    print("📚 SMPLX关节定义参考")
    print("-" * 80)
    print(f"   Total joints: {joints_3d.shape[0]}")
    print(f"   - Body joints (0-24): 25个")
    print(f"   - Left hand joints (25-45): 21个 ⭐")
    print(f"   - Right hand joints (46-66): 21个 ⭐")
    print(f"   - Face joints (67+): {joints_3d.shape[0] - 67}个")
    print(f"   - Total expected: 144 (body 25 + hands 42 + face 77)")
    
    # 验证
    if joints_3d.shape[0] == 144:
        print(f"\n   ✅ 维度匹配！joints_3d确实是 (144, 3) - 包含完整的21个手部关节！")
    elif joints_3d.shape[0] == 127:
        print(f"\n   ⚠️  仍然是旧格式 (127, 3) - 只有15个手部关节")
        print(f"       请检查 use_extra_joints 和 return_extra_joints 参数")
    else:
        print(f"\n   ⚠️  维度不匹配！预期144或127，实际{joints_3d.shape[0]}")
    
    print("\n" + "=" * 80)
    print("✅ 调试完成！")
    print("=" * 80)
    print(f"\n📂 输出文件位置:")
    print(f"   - NPY格式: {npy_path}")
    print(f"   - TXT格式: {txt_path}")
    print(f"\n💡 提示：可以用以下命令查看TXT文件：")
    print(f"   cat {txt_path}")


if __name__ == '__main__':
    main()
