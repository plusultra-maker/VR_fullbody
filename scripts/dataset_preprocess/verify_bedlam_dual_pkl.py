#!/usr/bin/env python3
"""
验证BEDLAM Dual-View PKL文件的完整性和格式

检查项：
1. 文件是否能正常加载
2. 数据格式是否正确
3. SMPLX参数维度是否正确
4. 图片路径是否有效
5. 统计信息
"""

import os
import pickle
import argparse
import numpy as np
from pathlib import Path


def verify_pkl(pkl_file, img_pov_dir=None, img_3rd_dir=None):
    """验证PKL文件"""
    
    print("=" * 80)
    print("🔍 BEDLAM Dual-View PKL验证")
    print("=" * 80)
    print(f"\n📂 PKL文件: {pkl_file}")
    
    # 检查文件存在
    if not os.path.exists(pkl_file):
        print(f"❌ 错误: 文件不存在!")
        return False
    
    file_size = os.path.getsize(pkl_file) / 1024 / 1024
    print(f"   文件大小: {file_size:.2f} MB")
    
    # 加载PKL
    print(f"\n📦 加载PKL文件...")
    try:
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        print(f"   ✅ 成功加载")
    except Exception as e:
        print(f"   ❌ 加载失败: {e}")
        return False
    
    # 检查顶层结构
    print(f"\n🔍 检查数据结构...")
    if 'data_list' not in data:
        print(f"   ❌ 缺少 'data_list' 字段")
        return False
    
    data_list = data['data_list']
    print(f"   ✅ 数据样本数: {len(data_list)}")
    
    if len(data_list) == 0:
        print(f"   ❌ 数据列表为空")
        return False
    
    # 检查第一个样本
    print(f"\n🔍 检查样本格式...")
    sample = data_list[0]
    
    required_fields = ['pov_img_path', '3rd_img_path', 'smplx_params', 
                       'mo2cap2_local_joints', 'renderpeople_local_joints']
    
    for field in required_fields:
        if field not in sample:
            print(f"   ❌ 缺少字段: {field}")
            return False
        print(f"   ✅ {field}: {type(sample[field])}")
    
    # 检查SMPLX参数
    print(f"\n🔍 检查SMPLX参数...")
    smplx_params = sample['smplx_params']
    
    required_smplx_fields = {
        'body_pose': 63,
        'betas': 10,
        'global_orient': 3,
        'transl': 3,
        'left_hand_pose': 45,
        'right_hand_pose': 45,
    }
    
    for field, expected_dim in required_smplx_fields.items():
        if field not in smplx_params:
            print(f"   ❌ 缺少SMPLX字段: {field}")
            return False
        
        param = smplx_params[field]
        if not isinstance(param, np.ndarray):
            print(f"   ❌ {field} 不是numpy数组")
            return False
        
        if param.shape[0] != expected_dim:
            print(f"   ❌ {field} 维度错误: 期望{expected_dim}, 实际{param.shape[0]}")
            return False
        
        print(f"   ✅ {field}: shape={param.shape}, dtype={param.dtype}")
    
    # 检查3D关节
    print(f"\n🔍 检查3D关节...")
    
    mo2cap2_joints = sample['mo2cap2_local_joints']
    if mo2cap2_joints.shape != (15, 3):
        print(f"   ❌ mo2cap2_local_joints 形状错误: {mo2cap2_joints.shape}")
        return False
    print(f"   ✅ mo2cap2_local_joints: {mo2cap2_joints.shape}")
    
    renderpeople_joints = sample['renderpeople_local_joints']
    if renderpeople_joints.shape != (55, 3):
        print(f"   ❌ renderpeople_local_joints 形状错误: {renderpeople_joints.shape}")
        return False
    print(f"   ✅ renderpeople_local_joints: {renderpeople_joints.shape}")
    
    # 检查图片路径
    if img_pov_dir and img_3rd_dir:
        print(f"\n🔍 检查图片文件...")
        
        missing_pov = 0
        missing_3rd = 0
        
        # 只检查前100个样本（避免太慢）
        check_samples = min(100, len(data_list))
        
        for i in range(check_samples):
            item = data_list[i]
            
            pov_path = os.path.join(img_pov_dir, item['pov_img_path'])
            if not os.path.exists(pov_path):
                missing_pov += 1
            
            third_path = os.path.join(img_3rd_dir, item['3rd_img_path'])
            if not os.path.exists(third_path):
                missing_3rd += 1
        
        if missing_pov > 0:
            print(f"   ⚠️  缺失POV图片: {missing_pov}/{check_samples}")
        else:
            print(f"   ✅ POV图片完整 (检查了{check_samples}个)")
        
        if missing_3rd > 0:
            print(f"   ⚠️  缺失3rd图片: {missing_3rd}/{check_samples}")
        else:
            print(f"   ✅ 3rd图片完整 (检查了{check_samples}个)")
    
    # 统计信息
    print(f"\n📊 数据集统计...")
    
    # 序列分布
    seq_nums = set()
    for item in data_list:
        # 从文件名提取序列号
        filename = item['pov_img_path']
        seq_num = filename.split('_')[1]
        seq_nums.add(seq_num)
    
    print(f"   总样本数: {len(data_list)}")
    print(f"   序列数: {len(seq_nums)}")
    print(f"   平均每序列帧数: {len(data_list) / len(seq_nums):.1f}")
    
    # 显示样本
    print(f"\n📋 样本数据 (第1个):")
    print(f"   POV图片: {sample['pov_img_path']}")
    print(f"   3rd图片: {sample['3rd_img_path']}")
    print(f"   Body pose: {sample['smplx_params']['body_pose'][:6]}... (前6维)")
    print(f"   Betas: {sample['smplx_params']['betas'][:5]}... (前5维)")
    print(f"   Global orient: {sample['smplx_params']['global_orient']}")
    print(f"   Translation: {sample['smplx_params']['transl']}")
    
    print(f"\n" + "=" * 80)
    print("✅ 验证通过!")
    print("=" * 80)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Verify BEDLAM dual-view PKL file')
    parser.add_argument('--pkl_file', type=str, required=True,
                        help='Path to PKL file')
    parser.add_argument('--img_pov_dir', type=str, default=None,
                        help='POV image directory (for checking file existence)')
    parser.add_argument('--img_3rd_dir', type=str, default=None,
                        help='3rd image directory (for checking file existence)')
    
    args = parser.parse_args()
    
    success = verify_pkl(args.pkl_file, args.img_pov_dir, args.img_3rd_dir)
    
    if not success:
        exit(1)


if __name__ == '__main__':
    main()
