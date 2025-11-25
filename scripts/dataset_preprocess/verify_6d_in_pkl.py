#!/usr/bin/env python3
"""
验证预处理后的PKL文件是否包含6D旋转表示
"""

import pickle
import numpy as np
from scipy.spatial.transform import Rotation as R


def rotation_6d_to_matrix(rot_6d):
    """6D表示 -> 旋转矩阵（Gram-Schmidt正交化）"""
    col1 = rot_6d[:3]
    col2 = rot_6d[3:]
    
    # Gram-Schmidt正交化
    x = col1 / np.linalg.norm(col1)
    y = col2 - np.dot(x, col2) * x
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    
    return np.stack([x, y, z], axis=1)


def verify_6d_consistency(pkl_path, num_samples=5):
    """
    验证PKL文件中的6D表示与轴角表示是否一致
    
    Args:
        pkl_path: PKL文件路径
        num_samples: 检查的样本数量
    """
    print(f"\n{'='*70}")
    print(f"验证PKL文件: {pkl_path}")
    print(f"{'='*70}\n")
    
    # 加载数据
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    print(f"总样本数: {len(data_list)}")
    
    # 检查数据结构
    sample = data_list[0]
    print(f"\n数据项包含的字段:")
    for key in sorted(sample.keys()):
        if isinstance(sample[key], np.ndarray):
            print(f"  - {key}: shape={sample[key].shape}, dtype={sample[key].dtype}")
        else:
            print(f"  - {key}: {type(sample[key])}")
    
    # 验证6D字段存在
    has_6d = 'global_orient_6d' in sample and 'body_pose_6d' in sample
    
    if not has_6d:
        print("\n❌ 错误: PKL文件中缺少6D旋转表示字段！")
        print("   需要字段: 'global_orient_6d', 'body_pose_6d'")
        return False
    
    print(f"\n✅ 6D旋转表示字段存在！")
    
    # 验证几个样本的一致性
    print(f"\n{'='*70}")
    print(f"验证6D表示与轴角表示的一致性（检查{num_samples}个样本）")
    print(f"{'='*70}\n")
    
    all_passed = True
    max_errors = {'global_orient': 0.0, 'body_pose': 0.0}
    
    num_samples = min(num_samples, len(data_list))
    
    for i in range(num_samples):
        sample = data_list[i]
        smplx_params = sample['smplx_params']
        
        # 验证global_orient
        global_orient_axis = smplx_params['global_orient']  # (3,)
        global_orient_6d = sample['global_orient_6d']  # (6,)
        
        # 从6D恢复旋转矩阵和轴角
        rot_matrix = rotation_6d_to_matrix(global_orient_6d)
        global_orient_recovered = R.from_matrix(rot_matrix).as_rotvec()
        
        error_global = np.linalg.norm(global_orient_axis - global_orient_recovered)
        max_errors['global_orient'] = max(max_errors['global_orient'], error_global)
        
        # 验证body_pose（21个关节）
        body_pose_axis = smplx_params['body_pose']  # (63,)
        body_pose_6d = sample['body_pose_6d']  # (126,)
        
        max_error_body = 0.0
        for j in range(21):
            axis_angle = body_pose_axis[j*3:(j+1)*3]
            rot_6d = body_pose_6d[j*6:(j+1)*6]
            
            rot_matrix = rotation_6d_to_matrix(rot_6d)
            axis_angle_recovered = R.from_matrix(rot_matrix).as_rotvec()
            
            error = np.linalg.norm(axis_angle - axis_angle_recovered)
            max_error_body = max(max_error_body, error)
        
        max_errors['body_pose'] = max(max_errors['body_pose'], max_error_body)
        
        status = "✅" if error_global < 1e-6 and max_error_body < 1e-6 else "❌"
        print(f"{status} 样本 {i}:")
        print(f"   global_orient误差: {error_global:.10f}")
        print(f"   body_pose最大误差: {max_error_body:.10f}")
        
        if error_global >= 1e-6 or max_error_body >= 1e-6:
            all_passed = False
    
    # 总结
    print(f"\n{'='*70}")
    print(f"验证总结")
    print(f"{'='*70}")
    print(f"检查样本数: {num_samples}")
    print(f"global_orient最大误差: {max_errors['global_orient']:.10f}")
    print(f"body_pose最大误差: {max_errors['body_pose']:.10f}")
    
    if all_passed:
        print(f"\n🎉 所有样本验证通过！6D表示与轴角表示完全一致！")
        return True
    else:
        print(f"\n⚠️  部分样本验证失败，请检查数据！")
        return False


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python verify_6d_in_pkl.py <pkl_file_path> [num_samples]")
        print("示例: python verify_6d_in_pkl.py /path/to/data.pkl 10")
        sys.exit(1)
    
    pkl_path = sys.argv[1]
    num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    
    verify_6d_consistency(pkl_path, num_samples)
