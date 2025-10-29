#!/usr/bin/env python3
"""
快速测试脚本：只处理前10帧来验证修复
- 检查local坐标（pelvis是否在原点）
- 检查手部姿势（特别是ring finger）
"""

import sys
import os
import pickle
import numpy as np

# 添加项目路径
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

# 导入预处理模块
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox import (
    scan_image_pairs, load_smplx_annotations, load_smplx_model,
    smplx_forward, extract_mo2cap2_joints, extract_wholebody_joints
)

def quick_test():
    print("=" * 80)
    print("🧪 快速测试：验证SMPLX关节提取修复")
    print("=" * 80)
    
    # 配置
    pov_img_dir = '/home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov'
    third_img_dir = '/home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat'
    smplx_dir = '/home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz'
    smplx_model_dir = '/home/boyang_intern/VR_fullbody/human_models'
    device = 'cuda'
    
    # 步骤1: 扫描图片（只取前10对）
    print("\n📂 扫描图片...")
    all_pairs = scan_image_pairs(pov_img_dir, third_img_dir)
    test_pairs = all_pairs[:10]  # 只测试前10帧
    print(f"   测试帧数: {len(test_pairs)}")
    
    # 步骤2: 加载SMPLX标注
    print("\n📦 加载SMPLX标注...")
    seq_data_dict = load_smplx_annotations(smplx_dir, test_pairs)
    
    # 步骤3: 加载SMPLX模型
    print("\n📦 加载SMPLX模型...")
    smplx_models = {}
    for gender in ['male', 'female']:
        print(f"   Loading {gender} model...")
        smplx_models[gender] = load_smplx_model(smplx_model_dir, gender, device)
    
    # 步骤4: 处理前几帧
    print("\n🔄 处理测试帧...")
    print("=" * 80)
    
    for i, pair in enumerate(test_pairs):
        seq_num = pair['seq_num']
        frame_num = pair['frame_num']
        
        if seq_num not in seq_data_dict:
            continue
        
        seq_data = seq_data_dict[seq_num]
        frame_id = int(frame_num)
        
        if frame_id >= len(seq_data['poses']):
            continue
        
        gender = seq_data['gender']
        if gender not in ['male', 'female']:
            continue
        
        # 提取SMPLX参数（使用修复后的切片）
        poses_frame = seq_data['poses'][frame_id].astype(np.float32)
        
        print(f"\n帧 {i+1}: seq_{seq_num}_frame_{frame_num} (gender={gender})")
        print(f"   poses shape: {poses_frame.shape} (应该是165)")
        
        smplx_params = {
            'body_pose': poses_frame[3:66],
            'betas': seq_data['betas'].astype(np.float32),
            'global_orient': seq_data['global_ori'][frame_id].astype(np.float32),
            'transl': seq_data['trans'][frame_id].astype(np.float32),
            'jaw_pose': poses_frame[66:69],
            'left_eye_pose': poses_frame[69:72],
            'right_eye_pose': poses_frame[72:75],
            'left_hand_pose': poses_frame[75:120],   # 修复：正确的左手
            'right_hand_pose': poses_frame[120:165], # 修复：正确的右手
        }
        
        print(f"   body_pose: {smplx_params['body_pose'].shape}")
        print(f"   left_hand_pose: {smplx_params['left_hand_pose'].shape}")
        print(f"   right_hand_pose: {smplx_params['right_hand_pose'].shape}")
        
        # SMPLX前向
        try:
            smplx_model = smplx_models[gender]
            joints_3d = smplx_forward(smplx_model, smplx_params, device)
            
            print(f"   SMPLX joints shape: {joints_3d.shape} (应该是127x3)")
            
            # 提取关节
            mo2cap2_joints = extract_mo2cap2_joints(joints_3d)
            wholebody_joints = extract_wholebody_joints(joints_3d)
            
            # 验证local坐标
            pelvis_wholebody = wholebody_joints[0]
            pelvis_is_zero = np.allclose(pelvis_wholebody, 0.0, atol=1e-5)
            
            print(f"   ✅ Mo2Cap2 joints: {mo2cap2_joints.shape}")
            print(f"   ✅ Wholebody joints: {wholebody_joints.shape}")
            print(f"   Pelvis (joint 0): [{pelvis_wholebody[0]:.6f}, {pelvis_wholebody[1]:.6f}, {pelvis_wholebody[2]:.6f}]")
            
            if pelvis_is_zero:
                print(f"   ✅ Pelvis在原点 - Local坐标转换成功！")
            else:
                print(f"   ❌ Pelvis不在原点 - 还有问题！")
            
            # 检查手部关节（ring finger）
            # 左手ring: joints 34-36 (wholebody indexing)
            # 右手ring: joints 49-51
            left_ring_1 = wholebody_joints[34]  # left_ring1
            left_ring_2 = wholebody_joints[35]  # left_ring2
            left_ring_3 = wholebody_joints[36]  # left_ring3
            
            print(f"   左手Ring Finger:")
            print(f"      Joint 34 (ring1): [{left_ring_1[0]:.3f}, {left_ring_1[1]:.3f}, {left_ring_1[2]:.3f}]")
            print(f"      Joint 35 (ring2): [{left_ring_2[0]:.3f}, {left_ring_2[1]:.3f}, {left_ring_2[2]:.3f}]")
            print(f"      Joint 36 (ring3): [{left_ring_3[0]:.3f}, {left_ring_3[1]:.3f}, {left_ring_3[2]:.3f}]")
            
            # 检查是否合理（不应该有极端值）
            if np.any(np.abs(wholebody_joints) > 5.0):
                print(f"   ⚠️  有关节坐标超出合理范围（>5m）")
            else:
                print(f"   ✅ 所有关节坐标在合理范围内")
            
        except Exception as e:
            print(f"   ❌ 错误: {e}")
            import traceback
            traceback.print_exc()
            break
        
        if i >= 2:  # 只测试前3帧
            print(f"\n   （跳过剩余帧以节省时间）")
            break
    
    print("\n" + "=" * 80)
    print("✅ 快速测试完成！")
    print("=" * 80)
    print("\n关键检查点:")
    print("1. ✅ Poses shape应该是(165,)")
    print("2. ✅ left_hand_pose和right_hand_pose应该是(45,)")
    print("3. ✅ Pelvis应该在[0, 0, 0]（local坐标）")
    print("4. ✅ 手部关节应该在合理范围内（-2m到2m）")
    print("\n如果以上都通过，说明修复成功！")
    print("现在可以运行完整预处理了。")

if __name__ == '__main__':
    quick_test()
