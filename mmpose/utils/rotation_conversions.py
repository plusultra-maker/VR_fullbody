"""
旋转表示转换工具（PyTorch版本，支持梯度反向传播）

支持的转换：
- 轴角（axis-angle）↔ 旋转矩阵（rotation matrix）
- 旋转矩阵 ↔ 6D连续表示
- 轴角 ↔ 6D连续表示

参考论文：
Zhou et al. "On the Continuity of Rotation Representations in Neural Networks" (CVPR 2019)
https://arxiv.org/abs/1812.07035
"""

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(rot_6d):
    """
    6D连续表示 -> 旋转矩阵（PyTorch版本，支持梯度）
    
    使用Gram-Schmidt正交化从6D表示恢复完整的3x3旋转矩阵
    
    Args:
        rot_6d: (B, 6) or (6,) or (B, N, 6)
            6D旋转表示 [col1_x, col1_y, col1_z, col2_x, col2_y, col2_z]
    
    Returns:
        rotation_matrix: (B, 3, 3) or (3, 3) or (B, N, 3, 3)
            旋转矩阵
    """
    original_shape = rot_6d.shape
    
    # 处理不同的输入形状
    if len(original_shape) == 1:  # (6,)
        rot_6d = rot_6d.unsqueeze(0)  # (1, 6)
        squeeze_batch = True
        squeeze_seq = False
    elif len(original_shape) == 2:  # (B, 6)
        squeeze_batch = False
        squeeze_seq = False
    elif len(original_shape) == 3:  # (B, N, 6)
        batch_size, seq_len, _ = rot_6d.shape
        rot_6d = rot_6d.reshape(-1, 6)  # (B*N, 6)
        squeeze_batch = False
        squeeze_seq = True
    else:
        raise ValueError(f"Unexpected input shape: {original_shape}")
    
    # 提取前两列
    col1 = rot_6d[:, :3]  # (B, 3)
    col2 = rot_6d[:, 3:]  # (B, 3)
    
    # Gram-Schmidt正交化
    # 第一列：归一化
    x = F.normalize(col1, dim=-1)  # (B, 3)
    
    # 第二列：正交化并归一化
    y = col2 - torch.sum(x * col2, dim=-1, keepdim=True) * x  # (B, 3)
    y = F.normalize(y, dim=-1)  # (B, 3)
    
    # 第三列：叉乘得到
    z = torch.cross(x, y, dim=-1)  # (B, 3)
    
    # 构建旋转矩阵
    rotation_matrix = torch.stack([x, y, z], dim=-1)  # (B, 3, 3)
    
    # 恢复原始形状
    if squeeze_batch:
        rotation_matrix = rotation_matrix.squeeze(0)  # (3, 3)
    elif squeeze_seq:
        rotation_matrix = rotation_matrix.reshape(batch_size, seq_len, 3, 3)  # (B, N, 3, 3)
    
    return rotation_matrix


def rotation_matrix_to_axis_angle(rotation_matrix, epsilon=1e-6):
    """
    旋转矩阵 -> 轴角表示（PyTorch版本，支持梯度）
    
    使用Rodrigues公式的逆变换
    
    Args:
        rotation_matrix: (B, 3, 3) or (3, 3) or (B, N, 3, 3)
            旋转矩阵
        epsilon: 数值稳定性参数
    
    Returns:
        axis_angle: (B, 3) or (3,) or (B, N, 3)
            轴角表示
    """
    original_shape = rotation_matrix.shape
    
    # 处理不同的输入形状
    if len(original_shape) == 2:  # (3, 3)
        rotation_matrix = rotation_matrix.unsqueeze(0)  # (1, 3, 3)
        squeeze_batch = True
        squeeze_seq = False
    elif len(original_shape) == 3:  # (B, 3, 3)
        squeeze_batch = False
        squeeze_seq = False
    elif len(original_shape) == 4:  # (B, N, 3, 3)
        batch_size, seq_len, _, _ = rotation_matrix.shape
        rotation_matrix = rotation_matrix.reshape(-1, 3, 3)  # (B*N, 3, 3)
        squeeze_batch = False
        squeeze_seq = True
    else:
        raise ValueError(f"Unexpected input shape: {original_shape}")
    
    batch_size = rotation_matrix.shape[0]
    
    # 计算旋转角度
    # trace = R[0,0] + R[1,1] + R[2,2]
    # cos(theta) = (trace - 1) / 2
    trace = rotation_matrix[:, 0, 0] + rotation_matrix[:, 1, 1] + rotation_matrix[:, 2, 2]
    cos_angle = (trace - 1.0) / 2.0
    
    # 限制cos_angle在[-1, 1]范围内（数值稳定性）
    cos_angle = torch.clamp(cos_angle, -1.0 + epsilon, 1.0 - epsilon)
    
    # 计算旋转角度
    angle = torch.acos(cos_angle)  # (B,)
    
    # 提取旋转轴
    # 当角度接近0或π时需要特殊处理
    
    # 正常情况：theta不接近0或π
    # axis = [R[2,1] - R[1,2], R[0,2] - R[2,0], R[1,0] - R[0,1]] / (2 * sin(theta))
    axis = torch.stack([
        rotation_matrix[:, 2, 1] - rotation_matrix[:, 1, 2],
        rotation_matrix[:, 0, 2] - rotation_matrix[:, 2, 0],
        rotation_matrix[:, 1, 0] - rotation_matrix[:, 0, 1]
    ], dim=-1)  # (B, 3)
    
    sin_angle = torch.sin(angle)
    axis = axis / (2.0 * sin_angle.unsqueeze(-1) + epsilon)
    
    # 轴角表示 = axis * angle
    axis_angle = axis * angle.unsqueeze(-1)  # (B, 3)
    
    # 特殊情况处理：角度接近0（单位矩阵）
    near_zero = angle < epsilon
    axis_angle[near_zero] = 0.0
    
    # 特殊情况处理：角度接近π
    # 此时需要从对角线元素提取轴
    near_pi = angle > (3.14159265 - epsilon)
    if near_pi.any():
        # 找到对角线最大元素对应的轴
        diag = torch.diagonal(rotation_matrix, dim1=-2, dim2=-1)  # (B, 3)
        max_diag_idx = torch.argmax(diag, dim=-1)  # (B,)
        
        for i in range(batch_size):
            if near_pi[i]:
                idx = max_diag_idx[i]
                axis_pi = torch.zeros(3, device=rotation_matrix.device)
                axis_pi[idx] = torch.sqrt((rotation_matrix[i, idx, idx] + 1.0) / 2.0)
                
                if idx == 0:
                    axis_pi[1] = rotation_matrix[i, 0, 1] / (2.0 * axis_pi[0])
                    axis_pi[2] = rotation_matrix[i, 0, 2] / (2.0 * axis_pi[0])
                elif idx == 1:
                    axis_pi[0] = rotation_matrix[i, 0, 1] / (2.0 * axis_pi[1])
                    axis_pi[2] = rotation_matrix[i, 1, 2] / (2.0 * axis_pi[1])
                else:
                    axis_pi[0] = rotation_matrix[i, 0, 2] / (2.0 * axis_pi[2])
                    axis_pi[1] = rotation_matrix[i, 1, 2] / (2.0 * axis_pi[2])
                
                axis_angle[i] = axis_pi * angle[i]
    
    # 恢复原始形状
    if squeeze_batch:
        axis_angle = axis_angle.squeeze(0)  # (3,)
    elif squeeze_seq:
        axis_angle = axis_angle.reshape(batch_size // seq_len, seq_len, 3)  # (B, N, 3)
    
    return axis_angle


def rotation_6d_to_axis_angle(rot_6d):
    """
    6D连续表示 -> 轴角表示（PyTorch版本，支持梯度）
    
    完整流程：6D -> 旋转矩阵 -> 轴角
    
    Args:
        rot_6d: (B, 6) or (6,) or (B, N, 6)
            6D旋转表示
    
    Returns:
        axis_angle: (B, 3) or (3,) or (B, N, 3)
            轴角表示
    """
    rotation_matrix = rotation_6d_to_matrix(rot_6d)
    axis_angle = rotation_matrix_to_axis_angle(rotation_matrix)
    return axis_angle


def batch_rotation_6d_to_axis_angle(rot_6d_batch):
    """
    批量6D表示 -> 轴角表示（用于body_pose的21个关节）
    
    Args:
        rot_6d_batch: (B, N*6) 
            N个关节的6D表示，例如 body_pose 是 (B, 126) = 21个关节 * 6维
    
    Returns:
        axis_angle_batch: (B, N*3)
            N个关节的轴角表示，例如 body_pose 是 (B, 63) = 21个关节 * 3维
    """
    batch_size = rot_6d_batch.shape[0]
    num_dims = rot_6d_batch.shape[1]
    
    assert num_dims % 6 == 0, f"Expected dimension to be multiple of 6, got {num_dims}"
    
    num_joints = num_dims // 6
    
    # Reshape: (B, N*6) -> (B, N, 6)
    rot_6d = rot_6d_batch.reshape(batch_size, num_joints, 6)
    
    # 转换: (B, N, 6) -> (B, N, 3)
    axis_angle = rotation_6d_to_axis_angle(rot_6d)
    
    # Reshape: (B, N, 3) -> (B, N*3)
    axis_angle_batch = axis_angle.reshape(batch_size, num_joints * 3)
    
    return axis_angle_batch


# ============================================================================
# 用于训练的Loss函数
# ============================================================================

def rotation_6d_loss(pred_6d, gt_6d, reduction='mean'):
    """
    计算6D旋转表示的L2 loss
    
    优点：
    1. 直接在6D空间计算，无需转换
    2. 连续可微，适合梯度下降
    3. 避免轴角表示的不连续性
    
    Args:
        pred_6d: (B, 6) or (B, N*6) 预测的6D表示
        gt_6d: (B, 6) or (B, N*6) 真值的6D表示
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        loss: scalar or (B,) depending on reduction
    """
    return F.mse_loss(pred_6d, gt_6d, reduction=reduction)


def rotation_geodesic_loss(pred_6d, gt_6d, reduction='mean'):
    """
    计算旋转的测地线距离loss（更精确但更复杂）
    
    测地线距离 = arccos((trace(R_pred^T @ R_gt) - 1) / 2)
    
    Args:
        pred_6d: (B, 6) 预测的6D表示
        gt_6d: (B, 6) 真值的6D表示
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        loss: scalar or (B,) depending on reduction
    """
    # 转换为旋转矩阵
    R_pred = rotation_6d_to_matrix(pred_6d)  # (B, 3, 3)
    R_gt = rotation_6d_to_matrix(gt_6d)  # (B, 3, 3)
    
    # 计算 R_pred^T @ R_gt
    R_diff = torch.bmm(R_pred.transpose(1, 2), R_gt)  # (B, 3, 3)
    
    # 计算trace
    trace = R_diff[:, 0, 0] + R_diff[:, 1, 1] + R_diff[:, 2, 2]  # (B,)
    
    # 测地线距离
    # 注意：trace可能因为数值误差略超出[-1, 3]范围，需要clamp
    cos_angle = (trace - 1.0) / 2.0
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    geodesic_distance = torch.acos(cos_angle)  # (B,)
    
    # 应用reduction
    if reduction == 'mean':
        return geodesic_distance.mean()
    elif reduction == 'sum':
        return geodesic_distance.sum()
    else:
        return geodesic_distance
