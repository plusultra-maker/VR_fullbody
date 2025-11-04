#!/usr/bin/env python3
"""
从已有PKL文件重新计算关节位置（跳过bbox检测）

功能：
- 读取已有的PKL文件（包含SMPLX参数和bbox）
- 使用SMPLX模型重新进行FK计算3D关节
- 更新关节数据为新格式：
  * smplx_body_joints (25, 3) - 以pelvis为原点
  * left_hand_local_joints (15, 3) - 以left_wrist为原点
  * right_hand_local_joints (15, 3) - 以right_wrist为原点
  * 保留原有的 mo2cap2_local_joints 和 wholebody_local_joints
- 保存为新的PKL文件

优势：
- 跳过耗时的bbox检测过程
- 只重新计算FK和关节提取（速度快）
- 保留所有其他信息（图片路径、bbox、SMPLX参数等）
"""

import os
import sys
import pickle
import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import from the main preprocessing script
from preprocess_bedlam_dual_with_bbox import (
    load_smplx_model,
    smplx_forward,
    extract_mo2cap2_joints,
    extract_body_joints,
    extract_left_hand_local_joints,
    extract_right_hand_local_joints,
    extract_wholebody_joints,
)


def recalculate_joints_from_pkl(
    input_pkl,
    output_pkl,
    smplx_model_dir,
    device='cuda',
):
    """
    从已有PKL重新计算关节位置
    
    Args:
        input_pkl: 输入PKL文件路径
        output_pkl: 输出PKL文件路径
        smplx_model_dir: SMPLX模型目录
        device: 'cuda' or 'cpu'
    """
    print("=" * 80)
    print("🔄 从已有PKL重新计算关节位置")
    print("=" * 80)
    print(f"   Input PKL: {input_pkl}")
    print(f"   Output PKL: {output_pkl}")
    print(f"   Device: {device}")
    
    # 步骤1: 加载已有PKL
    print("\n" + "=" * 80)
    print("📂 加载已有PKL文件")
    print("=" * 80)
    
    if not os.path.exists(input_pkl):
        print(f"❌ Error: Input PKL not found: {input_pkl}")
        sys.exit(1)
    
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"✅ Loaded {len(data_list)} samples")
    
    # 检查第一个样本的格式
    if len(data_list) > 0:
        sample = data_list[0]
        print(f"\n📊 Sample keys: {list(sample.keys())}")
        print(f"   Has smplx_params: {'smplx_params' in sample}")
        print(f"   Has bbox_3rd: {'bbox_3rd' in sample}")
        print(f"   Has mo2cap2_local_joints: {'mo2cap2_local_joints' in sample}")
        print(f"   Has wholebody_local_joints: {'wholebody_local_joints' in sample}")
    
    # 步骤2: 加载SMPLX模型
    print("\n" + "=" * 80)
    print("📦 加载SMPLX模型")
    print("=" * 80)
    
    smplx_models = {}
    for gender in ['male', 'female']:
        print(f"   Loading {gender} model...")
        smplx_models[gender] = load_smplx_model(smplx_model_dir, gender, device)
    print("✅ SMPLX models loaded (male, female)")
    
    # 步骤3: 重新计算关节
    print("\n" + "=" * 80)
    print("🔄 重新计算关节位置")
    print("=" * 80)
    
    updated_data_list = []
    skipped_count = 0
    
    for idx, data_item in enumerate(tqdm(data_list, desc="Recalculating joints")):
        # 检查必要字段
        if 'smplx_params' not in data_item:
            print(f"\n⚠️  Warning: Sample {idx} missing smplx_params, skipping")
            skipped_count += 1
            continue
        
        smplx_params = data_item['smplx_params']
        
        # 获取性别
        gender = smplx_params.get('gender', 'neutral')
        if gender == 'neutral':
            gender = 'male'  # 默认使用male模型
        
        # SMPLX前向传播
        try:
            smplx_model = smplx_models[gender]
            joints_3d = smplx_forward(smplx_model, smplx_params, device)
            
            # 提取关节
            mo2cap2_joints = extract_mo2cap2_joints(joints_3d)
            
            # ⭐ 新方案：拆分为 body + left hand local + right hand local
            body_joints = extract_body_joints(joints_3d)                      # (25, 3) 身体，以pelvis为原点
            left_hand_local_joints = extract_left_hand_local_joints(joints_3d)   # (15, 3) 左手，以left_wrist为原点
            right_hand_local_joints = extract_right_hand_local_joints(joints_3d) # (15, 3) 右手，以right_wrist为原点
            
            # 保留旧的wholebody（用于兼容性）
            wholebody_joints = extract_wholebody_joints(joints_3d)           # (55, 3) 全身，以pelvis为原点
            
        except Exception as e:
            print(f"\n❌ Error in SMPLX forward for sample {idx}: {e}")
            skipped_count += 1
            continue
        
        # 更新数据项（保留所有原有字段，更新关节数据）
        updated_item = data_item.copy()
        
        # 更新关节数据
        updated_item['mo2cap2_local_joints'] = mo2cap2_joints.astype(np.float32)
        updated_item['smplx_body_joints'] = body_joints.astype(np.float32)
        updated_item['left_hand_local_joints'] = left_hand_local_joints.astype(np.float32)
        updated_item['right_hand_local_joints'] = right_hand_local_joints.astype(np.float32)
        updated_item['wholebody_local_joints'] = wholebody_joints.astype(np.float32)
        
        updated_data_list.append(updated_item)
    
    print(f"\n✅ Recalculation complete!")
    print(f"   Successfully processed: {len(updated_data_list)} samples")
    print(f"   Skipped: {skipped_count} samples")
    
    # 步骤4: 保存新PKL
    print("\n" + "=" * 80)
    print("💾 保存更新后的PKL文件")
    print("=" * 80)
    
    output_data = {'data_list': updated_data_list}
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
    
    with open(output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"✅ Saved to: {output_pkl}")
    print(f"   File size: {os.path.getsize(output_pkl) / 1024 / 1024:.2f} MB")
    
    # 验证输出
    if len(updated_data_list) > 0:
        sample = updated_data_list[0]
        print(f"\n📊 Updated sample keys: {list(sample.keys())}")
        print(f"   smplx_body_joints shape: {sample['smplx_body_joints'].shape}")
        print(f"   left_hand_local_joints shape: {sample['left_hand_local_joints'].shape}")
        print(f"   right_hand_local_joints shape: {sample['right_hand_local_joints'].shape}")
        print(f"   mo2cap2_local_joints shape: {sample['mo2cap2_local_joints'].shape}")
        print(f"   wholebody_local_joints shape: {sample['wholebody_local_joints'].shape}")
    
    print("\n" + "=" * 80)
    print("✅ Done!")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Recalculate joints from existing PKL')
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
    
    # 运行重计算
    recalculate_joints_from_pkl(
        input_pkl=args.input_pkl,
        output_pkl=args.output_pkl,
        smplx_model_dir=args.smplx_model_dir,
        device=device,
    )


if __name__ == '__main__':
    main()
