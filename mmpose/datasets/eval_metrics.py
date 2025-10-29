# Copyright (c) OpenMMLab. All rights reserved.
"""
Evaluation metrics for BEDLAM Dual-View dataset

主要指标：
1. MPJPE (Mean Per Joint Position Error) - 平均关节位置误差
2. PA-MPJPE (Procrustes-Aligned MPJPE) - 对齐后的MPJPE
3. Per-joint errors - 每个关节的单独误差
"""

import numpy as np
import torch


def compute_mpjpe_np(pred_joints, target_joints):
    """
    计算MPJPE (numpy版本)
    
    Args:
        pred_joints (np.ndarray): 预测的3D关节 (N, 3) or (B, N, 3)
        target_joints (np.ndarray): GT 3D关节 (N, 3) or (B, N, 3)
    
    Returns:
        float: MPJPE值 (mm)
    """
    if pred_joints.ndim == 2:
        # (N, 3)
        error = np.linalg.norm(pred_joints - target_joints, axis=1).mean()
    else:
        # (B, N, 3)
        error = np.linalg.norm(pred_joints - target_joints, axis=2).mean()
    
    return error * 1000.0  # 转换为mm


def compute_pa_mpjpe_np(pred_joints, target_joints):
    """
    计算PA-MPJPE (Procrustes-Aligned MPJPE)
    
    Args:
        pred_joints (np.ndarray): 预测的3D关节 (N, 3) or (B, N, 3)
        target_joints (np.ndarray): GT 3D关节 (N, 3) or (B, N, 3)
    
    Returns:
        float: PA-MPJPE值 (mm)
    """
    if pred_joints.ndim == 2:
        # Single sample
        pred_joints = pred_joints[np.newaxis, ...]
        target_joints = target_joints[np.newaxis, ...]
    
    batch_size = pred_joints.shape[0]
    pa_errors = []
    
    for i in range(batch_size):
        pred = pred_joints[i]  # (N, 3)
        target = target_joints[i]  # (N, 3)
        
        # Center the predictions and targets
        pred_centered = pred - pred.mean(axis=0, keepdims=True)
        target_centered = target - target.mean(axis=0, keepdims=True)
        
        # Compute optimal rotation using SVD
        H = pred_centered.T @ target_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Ensure proper rotation (det(R) = 1)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        
        # Apply rotation and compute error
        pred_aligned = pred_centered @ R
        error = np.linalg.norm(pred_aligned - target_centered, axis=1).mean()
        pa_errors.append(error)
    
    return np.mean(pa_errors) * 1000.0  # 转换为mm


def evaluate_dual_view_results(results, dataset, metric='mpjpe'):
    """
    评估dual-view模型的预测结果
    
    Args:
        results (list): 模型预测结果列表
            每个元素是dict，包含：
            - 'smplx_params': SMPLX参数预测
            - 'joints_3d': 3D关节预测 (15, 3) Mo2Cap2 joints
        dataset: BedlamDualViewDataset实例
        metric (str or list): 评估指标，可选'mpjpe', 'pa-mpjpe', 'all'
    
    Returns:
        dict: 评估结果
            {
                'MPJPE': float (mm),
                'PA-MPJPE': float (mm),
                'Per-Joint-Error': list of float,
            }
    """
    if isinstance(metric, str):
        metrics = [metric]
    else:
        metrics = metric
    
    if 'all' in metrics:
        metrics = ['mpjpe', 'pa-mpjpe']
    
    # 收集所有预测和GT
    all_pred_joints = []
    all_gt_joints = []
    
    for idx, result in enumerate(results):
        # 获取预测的3D joints
        if 'joints_3d' in result:
            pred_joints = result['joints_3d']
        else:
            # 如果results中没有joints_3d，说明需要从SMPLX参数计算
            # 这种情况下需要在模型forward_test时直接返回joints_3d
            print("Warning: 'joints_3d' not found in results. Cannot compute MPJPE.")
            continue
        
        # 获取GT 3D joints
        gt_data = dataset[idx]
        gt_joints = gt_data['joints_3d_mo2cap2']  # (15, 3)
        
        # 转换为numpy
        if isinstance(pred_joints, torch.Tensor):
            pred_joints = pred_joints.cpu().numpy()
        if isinstance(gt_joints, torch.Tensor):
            gt_joints = gt_joints.cpu().numpy()
        
        all_pred_joints.append(pred_joints)
        all_gt_joints.append(gt_joints)
    
    # 转换为numpy数组
    all_pred_joints = np.array(all_pred_joints)  # (N_samples, 15, 3)
    all_gt_joints = np.array(all_gt_joints)      # (N_samples, 15, 3)
    
    # 计算指标
    eval_results = {}
    
    if 'mpjpe' in metrics:
        mpjpe = compute_mpjpe_np(all_pred_joints, all_gt_joints)
        eval_results['MPJPE'] = mpjpe
    
    if 'pa-mpjpe' in metrics:
        pa_mpjpe = compute_pa_mpjpe_np(all_pred_joints, all_gt_joints)
        eval_results['PA-MPJPE'] = pa_mpjpe
    
    # Per-joint errors
    if len(all_pred_joints) > 0:
        per_joint_errors = np.linalg.norm(
            all_pred_joints - all_gt_joints, axis=2
        ).mean(axis=0) * 1000.0  # (15,) in mm
        eval_results['Per-Joint-Error'] = per_joint_errors.tolist()
        
        # Joint names (Mo2Cap2)
        joint_names = [
            'Pelvis', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee',
            'L_Ankle', 'R_Ankle', 'L_Foot', 'R_Foot',
            'Spine', 'Neck', 'Head', 'L_Collar', 'R_Collar', 'L_Shoulder'
        ]
        
        # Per-joint breakdown
        per_joint_dict = {}
        for i, name in enumerate(joint_names):
            per_joint_dict[name] = float(per_joint_errors[i])
        eval_results['Per-Joint-Breakdown'] = per_joint_dict
    
    return eval_results


def print_eval_results(eval_results):
    """
    打印评估结果（格式化输出）
    
    Args:
        eval_results (dict): evaluate_dual_view_results的返回值
    """
    print("\n" + "="*80)
    print("  Evaluation Results (BEDLAM Dual-View)")
    print("="*80)
    
    if 'MPJPE' in eval_results:
        print(f"\n  📊 MPJPE: {eval_results['MPJPE']:.2f} mm")
    
    if 'PA-MPJPE' in eval_results:
        print(f"  📊 PA-MPJPE: {eval_results['PA-MPJPE']:.2f} mm")
    
    if 'Per-Joint-Breakdown' in eval_results:
        print(f"\n  📋 Per-Joint Errors:")
        for joint_name, error in eval_results['Per-Joint-Breakdown'].items():
            print(f"      {joint_name:15s}: {error:6.2f} mm")
    
    print("\n" + "="*80)
