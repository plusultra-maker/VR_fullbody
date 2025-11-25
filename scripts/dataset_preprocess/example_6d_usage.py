#!/usr/bin/env python3
"""
6D连续旋转表示使用示例

展示如何在模型训练中使用6D表示，以及如何转换回轴角或旋转矩阵。

参考论文：
Zhou et al. "On the Continuity of Rotation Representations in Neural Networks" (CVPR 2019)
https://arxiv.org/abs/1812.07035
"""

import torch
import numpy as np
from scipy.spatial.transform import Rotation as R


# ============================================================================
# PyTorch版本的转换函数（用于模型中）
# ============================================================================

def rotation_6d_to_matrix_torch(rot_6d):
    """
    6D连续表示 -> 旋转矩阵（PyTorch版本）
    
    使用Gram-Schmidt正交化从6D表示恢复完整的3x3旋转矩阵
    
    Args:
        rot_6d: (B, 6) or (6,) 6D旋转表示 [col1_x, col1_y, col1_z, col2_x, col2_y, col2_z]
    
    Returns:
        rotation_matrix: (B, 3, 3) or (3, 3) 旋转矩阵
    """
    # 处理单个样本或批量
    if rot_6d.dim() == 1:
        rot_6d = rot_6d.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    batch_size = rot_6d.shape[0]
    
    # 提取前两列
    col1 = rot_6d[:, :3]  # (B, 3)
    col2 = rot_6d[:, 3:]  # (B, 3)
    
    # Gram-Schmidt正交化
    # 第一列：归一化
    x = col1 / torch.norm(col1, dim=1, keepdim=True)  # (B, 3)
    
    # 第二列：正交化并归一化
    y = col2 - torch.sum(x * col2, dim=1, keepdim=True) * x  # (B, 3)
    y = y / torch.norm(y, dim=1, keepdim=True)  # (B, 3)
    
    # 第三列：叉乘得到
    z = torch.cross(x, y, dim=1)  # (B, 3)
    
    # 构建旋转矩阵
    rotation_matrix = torch.stack([x, y, z], dim=2)  # (B, 3, 3)
    
    if squeeze_output:
        rotation_matrix = rotation_matrix.squeeze(0)
    
    return rotation_matrix


def rotation_matrix_to_axis_angle_torch(rotation_matrix):
    """
    旋转矩阵 -> 轴角表示（PyTorch版本）
    
    注意：此函数使用scipy进行转换，需要CPU操作
    如果需要GPU全流程，建议使用pytorch3d库
    
    Args:
        rotation_matrix: (B, 3, 3) or (3, 3) 旋转矩阵
    
    Returns:
        axis_angle: (B, 3) or (3,) 轴角表示
    """
    # 处理单个样本或批量
    if rotation_matrix.dim() == 2:
        rotation_matrix = rotation_matrix.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    batch_size = rotation_matrix.shape[0]
    
    # 转换为numpy（需要CPU）
    device = rotation_matrix.device
    rot_matrices_np = rotation_matrix.detach().cpu().numpy()
    
    # 使用scipy进行转换
    axis_angles = []
    for i in range(batch_size):
        rot = R.from_matrix(rot_matrices_np[i])
        axis_angles.append(rot.as_rotvec())
    
    axis_angles = np.stack(axis_angles, axis=0)
    axis_angles = torch.from_numpy(axis_angles).to(device).float()
    
    if squeeze_output:
        axis_angles = axis_angles.squeeze(0)
    
    return axis_angles


def rotation_6d_to_axis_angle_torch(rot_6d):
    """
    6D连续表示 -> 轴角表示（PyTorch版本）
    
    Args:
        rot_6d: (B, 6) or (6,) 6D旋转表示
    
    Returns:
        axis_angle: (B, 3) or (3,) 轴角表示
    """
    rotation_matrix = rotation_6d_to_matrix_torch(rot_6d)
    axis_angle = rotation_matrix_to_axis_angle_torch(rotation_matrix)
    return axis_angle


# ============================================================================
# 模型输出处理示例
# ============================================================================

def process_model_output_example(global_orient_6d_pred, body_pose_6d_pred):
    """
    处理模型预测的6D旋转表示，转换为SMPLX所需的轴角表示
    
    Args:
        global_orient_6d_pred: (B, 6) 预测的global_orient 6D表示
        body_pose_6d_pred: (B, 126) 预测的body_pose 6D表示（21个关节*6维）
    
    Returns:
        global_orient: (B, 3) 轴角表示
        body_pose: (B, 63) 轴角表示（21个关节*3维）
    """
    batch_size = global_orient_6d_pred.shape[0]
    
    # 转换global_orient
    global_orient = rotation_6d_to_axis_angle_torch(global_orient_6d_pred)  # (B, 3)
    
    # 转换body_pose（21个关节）
    body_pose_list = []
    for i in range(21):
        rot_6d = body_pose_6d_pred[:, i*6:(i+1)*6]  # (B, 6)
        axis_angle = rotation_6d_to_axis_angle_torch(rot_6d)  # (B, 3)
        body_pose_list.append(axis_angle)
    
    body_pose = torch.cat(body_pose_list, dim=1)  # (B, 63)
    
    return global_orient, body_pose


# ============================================================================
# Loss计算示例
# ============================================================================

def rotation_6d_loss(pred_6d, gt_6d):
    """
    计算6D旋转表示的L2 loss
    
    优点：
    1. 直接在6D空间计算，无需转换
    2. 连续可微，适合梯度下降
    3. 避免轴角表示的不连续性
    
    Args:
        pred_6d: (B, 6) or (B, N*6) 预测的6D表示
        gt_6d: (B, 6) or (B, N*6) 真值的6D表示
    
    Returns:
        loss: scalar
    """
    return torch.nn.functional.mse_loss(pred_6d, gt_6d)


def rotation_geodesic_loss(pred_6d, gt_6d):
    """
    计算旋转的测地线距离loss（更精确但更复杂）
    
    测地线距离 = arccos((trace(R_pred^T @ R_gt) - 1) / 2)
    
    Args:
        pred_6d: (B, 6) 预测的6D表示
        gt_6d: (B, 6) 真值的6D表示
    
    Returns:
        loss: scalar
    """
    # 转换为旋转矩阵
    R_pred = rotation_6d_to_matrix_torch(pred_6d)  # (B, 3, 3)
    R_gt = rotation_6d_to_matrix_torch(gt_6d)  # (B, 3, 3)
    
    # 计算 R_pred^T @ R_gt
    R_diff = torch.bmm(R_pred.transpose(1, 2), R_gt)  # (B, 3, 3)
    
    # 计算trace
    trace = R_diff[:, 0, 0] + R_diff[:, 1, 1] + R_diff[:, 2, 2]  # (B,)
    
    # 测地线距离
    # 注意：trace可能因为数值误差略超出[-1, 3]范围，需要clamp
    cos_angle = (trace - 1) / 2
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    geodesic_distance = torch.acos(cos_angle)  # (B,)
    
    # 返回平均loss
    loss = geodesic_distance.mean()
    
    return loss


# ============================================================================
# 使用示例
# ============================================================================

def example_usage():
    """完整的使用示例"""
    
    print("="*70)
    print("6D连续旋转表示使用示例")
    print("="*70)
    
    # 模拟模型预测（batch_size=4）
    batch_size = 4
    
    # 模型预测的6D表示
    global_orient_6d_pred = torch.randn(batch_size, 6)
    body_pose_6d_pred = torch.randn(batch_size, 126)  # 21个关节 * 6维
    
    # Ground truth（从数据集加载）
    global_orient_6d_gt = torch.randn(batch_size, 6)
    body_pose_6d_gt = torch.randn(batch_size, 126)
    
    print(f"\n1. 模型输出形状:")
    print(f"   global_orient_6d: {global_orient_6d_pred.shape}")
    print(f"   body_pose_6d: {body_pose_6d_pred.shape}")
    
    # 计算loss（直接在6D空间）
    print(f"\n2. 计算Loss:")
    loss_global = rotation_6d_loss(global_orient_6d_pred, global_orient_6d_gt)
    loss_body = rotation_6d_loss(body_pose_6d_pred, body_pose_6d_gt)
    
    print(f"   global_orient loss (MSE): {loss_global.item():.6f}")
    print(f"   body_pose loss (MSE): {loss_body.item():.6f}")
    
    # 计算测地线距离loss（更精确）
    loss_global_geodesic = rotation_geodesic_loss(
        global_orient_6d_pred[:, :6], 
        global_orient_6d_gt[:, :6]
    )
    print(f"   global_orient loss (Geodesic): {loss_global_geodesic.item():.6f} rad")
    
    # 转换为轴角表示（用于SMPLX前向传播）
    print(f"\n3. 转换为轴角表示（用于SMPLX）:")
    global_orient_axis, body_pose_axis = process_model_output_example(
        global_orient_6d_pred, 
        body_pose_6d_pred
    )
    
    print(f"   global_orient (axis-angle): {global_orient_axis.shape}")
    print(f"   body_pose (axis-angle): {body_pose_axis.shape}")
    
    # 转换为旋转矩阵（如果需要）
    print(f"\n4. 转换为旋转矩阵:")
    rot_matrices = rotation_6d_to_matrix_torch(global_orient_6d_pred)
    print(f"   rotation_matrices: {rot_matrices.shape}")
    
    # 验证旋转矩阵的正交性
    should_be_identity = torch.bmm(rot_matrices, rot_matrices.transpose(1, 2))
    identity_error = torch.abs(should_be_identity - torch.eye(3).unsqueeze(0)).max()
    print(f"   正交性误差: {identity_error.item():.10f}")
    
    print(f"\n{'='*70}")
    print("示例完成！")
    print("="*70)


if __name__ == "__main__":
    example_usage()
