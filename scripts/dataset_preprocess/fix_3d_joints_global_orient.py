#!/usr/bin/env python3
"""
修复PKL文件中的3D关节GT - 将global_orient设为0后重新计算

问题：
- Preprocessing时使用了真实的global_orient进行FK，导致3D joints是全局旋转过的
- Training时模型不预测global_orient（只预测body_pose, betas, hand_pose），
  因此训练中FK使用global_orient=0
- 这导致GT和预测的3D joints不在同一个坐标系，loss无法正确优化

解决方案：
- 加载已有的PKL文件（包含bbox等信息，不需要重新检测）
- 对每个样本，将global_orient设为0后重新进行SMPLX FK
- 重新计算mo2cap2_local_joints和wholebody_local_joints
- 覆盖写回PKL文件

用法：
python scripts/dataset_preprocess/fix_3d_joints_global_orient.py \
    --input_pkl data/bedlam_dual/annotations/bedlam_dual_full.pkl \
    --output_pkl data/bedlam_dual/annotations/bedlam_dual_full_fixed.pkl \
    --smplx_model_dir human_models
"""

import os
import sys
import argparse
import pickle
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# SMPLX模型加载和前向传播（global_orient=0版本）
# ============================================================================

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


def smplx_forward_zero_global_orient(smplx_model, smplx_params, device='cuda'):
    """
    SMPLX前向传播，获取3D关节位置（global_orient强制设为0）
    
    Args:
        smplx_model: SMPLX模型
        smplx_params: dict包含 body_pose, betas, transl, hand_pose等
        device: 'cuda' or 'cpu'
    
    Returns:
        joints_3d: (127, 3) numpy array, SMPLX 3D关节位置
    """
    # 转换为tensor并移到设备
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(device)
        return x
    
    # ⭐⭐⭐ 关键修改：强制global_orient=0 ⭐⭐⭐
    global_orient_zero = torch.zeros(1, 3, device=device)
    
    # SMPLX前向
    output = smplx_model(
        body_pose=to_tensor(smplx_params['body_pose']).reshape(1, -1),
        betas=to_tensor(smplx_params['betas']).unsqueeze(0),
        global_orient=global_orient_zero,  # ← 强制设为0
        transl=to_tensor(smplx_params['transl']).unsqueeze(0),
        jaw_pose=to_tensor(smplx_params.get('jaw_pose', np.zeros(3))).reshape(1, -1),
        leye_pose=to_tensor(smplx_params.get('left_eye_pose', np.zeros(3))).reshape(1, -1),
        reye_pose=to_tensor(smplx_params.get('right_eye_pose', np.zeros(3))).reshape(1, -1),
        left_hand_pose=to_tensor(smplx_params.get('left_hand_pose', np.zeros(45))).reshape(1, -1),
        right_hand_pose=to_tensor(smplx_params.get('right_hand_pose', np.zeros(45))).reshape(1, -1),
        return_verts=False,
        return_full_pose=False,
    )
    
    joints_3d = output.joints[0].detach().cpu().numpy()
    return joints_3d


def extract_mo2cap2_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Mo2Cap2的15个身体关节
    
    Mo2Cap2关节定义（基于mmpose/data/keypoints_mapping/mo2cap2.py）:
    0: neck, 1: right_shoulder, 2: right_elbow, 3: right_wrist,
    4: left_shoulder, 5: left_elbow, 6: left_wrist,
    7: right_hip, 8: right_knee, 9: right_ankle, 10: right_foot,
    11: left_hip, 12: left_knee, 13: left_ankle, 14: left_foot
    """
    # SMPLX到Mo2Cap2的映射
    mo2cap2_from_smplx_mapping = [
        12,  # neck
        17,  # right_shoulder
        19,  # right_elbow
        21,  # right_wrist
        16,  # left_shoulder
        18,  # left_elbow
        20,  # left_wrist
         2,  # right_hip
         5,  # right_knee
         8,  # right_ankle
        11,  # right_foot
         1,  # left_hip
         4,  # left_knee
         7,  # left_ankle
        10,  # left_foot
    ]
    
    mo2cap2_joints = smplx_joints[mo2cap2_from_smplx_mapping]  # (15, 3)
    
    # 转换为local坐标：减去pelvis (index 0)
    pelvis_pos = smplx_joints[0]  # (3,)
    mo2cap2_joints = mo2cap2_joints - pelvis_pos
    
    return mo2cap2_joints


def extract_wholebody_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Wholebody 55个关节
    
    包含：
    - 0-24: 身体25个关节
    - 25-39: 左手15个关节
    - 40-54: 右手15个关节
    """
    wholebody_indices = list(range(55))
    wholebody_joints = smplx_joints[wholebody_indices]  # (55, 3)
    
    # 转换为local坐标：减去pelvis (index 0)
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos
    
    return wholebody_joints


# ============================================================================
# 主处理流程
# ============================================================================

def fix_pkl_3d_joints(input_pkl, output_pkl, smplx_models, device='cuda'):
    """
    修复PKL文件中的3D关节GT
    
    Args:
        input_pkl: 输入PKL文件路径
        output_pkl: 输出PKL文件路径
        smplx_models: SMPLX模型字典 {'male': model, 'female': model}
        device: 'cuda' or 'cpu'
    
    Returns:
        fixed_data: 修复后的数据
    """
    print("\n" + "=" * 80)
    print("🔄 加载PKL文件")
    print("=" * 80)
    print(f"   Input: {input_pkl}")
    
    # 加载PKL
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    else:
        data_list = data
    
    print(f"   Total samples: {len(data_list)}")
    
    # 统计信息
    gender_stats = {'male': 0, 'female': 0, 'unknown': 0}
    
    print("\n" + "=" * 80)
    print("🔄 重新计算3D关节（global_orient=0）")
    print("=" * 80)
    
    for idx in tqdm(range(len(data_list)), desc="Fixing 3D joints"):
        sample = data_list[idx]
        smplx_params = sample['smplx_params']
        
        # 确定性别
        gender = smplx_params.get('gender', 'neutral')
        if gender not in ['male', 'female']:
            gender = 'male'  # 默认使用male模型
            gender_stats['unknown'] += 1
        else:
            gender_stats[gender] += 1
        
        smplx_model = smplx_models[gender]
        
        # ⭐ 核心修改：使用global_orient=0进行FK
        try:
            smplx_joints = smplx_forward_zero_global_orient(
                smplx_model, 
                smplx_params, 
                device=device
            )
            
            # 重新提取Mo2Cap2和Wholebody关节
            mo2cap2_joints = extract_mo2cap2_joints(smplx_joints)
            wholebody_joints = extract_wholebody_joints(smplx_joints)
            
            # 覆盖原有数据
            sample['mo2cap2_local_joints'] = mo2cap2_joints.astype(np.float32)
            sample['wholebody_local_joints'] = wholebody_joints.astype(np.float32)
            
        except Exception as e:
            print(f"\n❌ Error processing sample {idx}: {e}")
            print(f"   Skipping this sample (keeping original joints)")
            continue
    
    print(f"\n✅ Processing complete!")
    print(f"   Gender statistics:")
    print(f"     Male: {gender_stats['male']}")
    print(f"     Female: {gender_stats['female']}")
    print(f"     Unknown: {gender_stats['unknown']}")
    
    # 保存修复后的PKL
    print("\n" + "=" * 80)
    print("💾 保存修复后的PKL文件")
    print("=" * 80)
    print(f"   Output: {output_pkl}")
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
    
    output_data = {'data_list': data_list} if isinstance(data, dict) else data_list
    
    with open(output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"✅ Saved to: {output_pkl}")
    print(f"   File size: {os.path.getsize(output_pkl) / 1024 / 1024:.2f} MB")
    
    return output_data


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Fix 3D joints in PKL by setting global_orient=0')
    parser.add_argument('--input_pkl', type=str, required=True,
                        help='Input PKL file path')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='Output PKL file path')
    parser.add_argument('--smplx_model_dir', type=str, required=True,
                        help='SMPLX model directory')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU instead of GPU')
    parser.add_argument('--gpu_id', type=int, default=None,
                        help='Specific GPU ID to use (default: auto-select)')
    
    args = parser.parse_args()
    
    # 设置设备
    device = 'cpu' if args.cpu else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  Warning: CUDA not available, using CPU")
        device = 'cpu'
    elif device == 'cuda' and args.gpu_id is not None:
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"   Using GPU {args.gpu_id}")
    
    print("=" * 80)
    print("🔧 修复PKL文件中的3D关节GT（global_orient=0）")
    print("=" * 80)
    print(f"   Device: {device}")
    print(f"   Input PKL: {args.input_pkl}")
    print(f"   Output PKL: {args.output_pkl}")
    print(f"   SMPLX models: {args.smplx_model_dir}")
    
    # 检查输入文件
    if not os.path.exists(args.input_pkl):
        print(f"❌ Error: Input PKL not found: {args.input_pkl}")
        sys.exit(1)
    
    # 加载SMPLX模型
    print("\n" + "=" * 80)
    print("📦 加载SMPLX模型")
    print("=" * 80)
    
    smplx_models = {}
    for gender in ['male', 'female']:
        print(f"   Loading {gender} model...")
        smplx_models[gender] = load_smplx_model(args.smplx_model_dir, gender, device)
    
    print("✅ SMPLX models loaded (male, female)")
    
    # 修复3D关节
    fixed_data = fix_pkl_3d_joints(
        input_pkl=args.input_pkl,
        output_pkl=args.output_pkl,
        smplx_models=smplx_models,
        device=device
    )
    
    print("\n" + "=" * 80)
    print("✅ Done!")
    print("=" * 80)
    print(f"\n下一步操作：")
    print(f"1. 检查修复后的PKL文件：")
    print(f"   ls -lh {args.output_pkl}")
    print(f"\n2. 运行split脚本生成train/val/test split：")
    print(f"   python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \\")
    print(f"       --input_pkl {args.output_pkl} \\")
    print(f"       --output_dir {os.path.dirname(args.output_pkl)}")
    print(f"\n3. 重启训练实验（使用修复后的数据）")


if __name__ == '__main__':
    main()
