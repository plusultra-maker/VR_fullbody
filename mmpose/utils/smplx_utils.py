# Copyright (c) OpenMMLab. All rights reserved.
"""
SMPLX工具函数：用于SMPLX参数到3D关节的转换

主要功能：
1. 加载SMPLX模型
2. 从SMPLX参数前向传播得到3D关节
3. 提取Mo2Cap2关节（15个身体关节）
4. 计算MPJPE (Mean Per Joint Position Error)
"""

import torch
import torch.nn as nn
import numpy as np
import os

try:
    import smplx
except ImportError:
    smplx = None
    print("Warning: smplx library not found. SMPLX forward kinematics will not be available.")


# Mo2Cap2关节索引（基于SMPLX 127个关节）
MO2CAP2_JOINT_INDICES = [0, 1, 2, 4, 5, 7, 8, 10, 11, 12, 15, 16, 17, 18, 19]
# 对应关节名：
# 0: Pelvis, 1: L_Hip, 2: R_Hip, 4: L_Knee, 5: R_Knee,
# 7: L_Ankle, 8: R_Ankle, 10: L_Foot, 11: R_Foot,
# 12: Spine, 15: Neck, 16: Head, 17: L_Collar, 18: R_Collar, 19: L_Shoulder


def load_smplx_model(smplx_model_dir, gender='neutral', device='cuda'):
    """
    加载SMPLX模型
    
    Args:
        smplx_model_dir (str): SMPLX模型目录路径
        gender (str): 'neutral', 'male', or 'female'
        device (str): 'cuda' or 'cpu'
    
    Returns:
        smplx_model: SMPLX模型实例
    """
    try:
        import smplx
    except ImportError:
        raise ImportError(
            "smplx library not found. Please install with: pip install smplx"
        )
    
    # 处理路径（如果路径以/smplx结尾，去掉它）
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


class SMPLXForwardKinematics(nn.Module):
    """
    SMPLX前向运动学模块（简化版）
    
    只用于计算Mo2Cap2的15个身体关节，不涉及手部
    """
    
    def __init__(self, smplx_model_dir, gender='male', device='cuda'):
        """
        Initialize SMPLX forward kinematics module.
        
        Args:
            smplx_model_dir: Path to SMPLX model directory (parent of 'smplx' folder)
            gender: Gender of the model ('male', 'female')
            device: Device to run the model on
        """
        super().__init__()
        self.smplx_model_dir = smplx_model_dir
        self.gender = gender
        self.device = device
        self.smplx_model = None
        
        # Load SMPLX model
        try:
            if smplx is None:
                raise ImportError("smplx library is not available")
                
            if not os.path.exists(smplx_model_dir):
                raise FileNotFoundError(f"SMPLX model directory not found: {smplx_model_dir}")
            
            # 参考preprocess_bedlam_dual_data.py的加载方式
            # batch_size=1因为我们会循环处理每个样本
            self.smplx_model = smplx.create(
                model_path=smplx_model_dir,
                model_type='smplx',
                gender=gender,
                use_face_contour=False,
                num_betas=10,
                num_expression_coeffs=10,
                ext='npz',
                use_pca=False,
                flat_hand_mean=False,
                use_hands=True,   # Keep True to match preprocessing script
                use_face=True,    # Keep True to match preprocessing script
                batch_size=1,     # 处理单个样本
            ).to(device)
            self.smplx_model.eval()
        except Exception as e:
            print(f"Warning: Failed to load SMPLX model: {e}")
            print("SMPLX forward kinematics will not be available")
    
    def forward(self, body_pose, global_orient, betas, left_hand_pose=None, right_hand_pose=None):
        """
        SMPLX前向传播（完全对齐preprocess_bedlam_dual_with_bbox.py的实现）
        
        由于SMPLX模型的batch_size必须与输入匹配，这里采用循环处理每个样本
        
        Args:
            body_pose (Tensor): Body pose parameters (B, 63)
            global_orient (Tensor): Global orientation (B, 3)
            betas (Tensor): Shape parameters (B, 10)
            left_hand_pose (Tensor, optional): Left hand pose (B, 45). Default: zeros
            right_hand_pose (Tensor, optional): Right hand pose (B, 45). Default: zeros
        
        Returns:
            joints_3d (Tensor): 3D joint positions (B, 127, 3)
        """
        if self.smplx_model is None:
            raise RuntimeError("SMPLX model not loaded!")
        
        batch_size = body_pose.shape[0]
        
        # 准备hand poses（如果未提供则使用0）
        if left_hand_pose is None:
            left_hand_pose = torch.zeros(batch_size, 45, device=self.device)
        if right_hand_pose is None:
            right_hand_pose = torch.zeros(batch_size, 45, device=self.device)
        
        # 准备transl（对local joints没有影响）
        transl = torch.zeros(3, device=self.device)
        
        # 逐个样本处理（照搬preprocessing script的单样本处理方式）
        all_joints = []
        
        for i in range(batch_size):
            # 准备单个样本的参数
            single_params = {
                'body_pose': body_pose[i:i+1],          # (1, 63)
                'global_orient': global_orient[i:i+1],  # (1, 3)
                'betas': betas[i:i+1],                  # (1, 10)
                'transl': transl.unsqueeze(0),          # (1, 3)
                'left_hand_pose': left_hand_pose[i:i+1],   # (1, 45)
                'right_hand_pose': right_hand_pose[i:i+1], # (1, 45)
            }
            
            # SMPLX前向传播
            with torch.no_grad():
                output = self.smplx_model(
                    body_pose=single_params['body_pose'],
                    global_orient=single_params['global_orient'],
                    betas=single_params['betas'],
                    transl=single_params['transl'],
                    left_hand_pose=single_params['left_hand_pose'],
                    right_hand_pose=single_params['right_hand_pose'],
                    return_verts=False,
                )
            
            all_joints.append(output.joints)  # (1, 127, 3)
        
        # 合并为batch (B, 127, 3)
        joints_3d = torch.cat(all_joints, dim=0)
        
        return joints_3d
    
    def extract_mo2cap2_joints(self, joints_3d):
        """
        从SMPLX 127个关节中提取Mo2Cap2 15个关节
        （完全对齐preprocess_bedlam_dual_with_bbox.py的实现）
        
        Mo2Cap2关节定义:
        0: neck, 1: right_shoulder, 2: right_elbow, 3: right_wrist,
        4: left_shoulder, 5: left_elbow, 6: left_wrist,
        7: right_hip, 8: right_knee, 9: right_ankle, 10: right_foot,
        11: left_hip, 12: left_knee, 13: left_ankle, 14: left_foot
        
        Args:
            joints_3d (Tensor): SMPLX joints (B, 127, 3)
        
        Returns:
            mo2cap2_joints (Tensor): Mo2Cap2 joints (B, 15, 3) in local coordinates
        """
        # 使用预处理脚本中的正确映射
        # SMPLX到Mo2Cap2的映射（基于关节名称匹配）
        mo2cap2_from_smplx_mapping = [
            12,  # Mo2Cap2[0]: neck          <- SMPLX[12]: neck
            17,  # Mo2Cap2[1]: right_shoulder <- SMPLX[17]: right_shoulder
            19,  # Mo2Cap2[2]: right_elbow    <- SMPLX[19]: right_elbow
            21,  # Mo2Cap2[3]: right_wrist    <- SMPLX[21]: right_wrist
            16,  # Mo2Cap2[4]: left_shoulder  <- SMPLX[16]: left_shoulder
            18,  # Mo2Cap2[5]: left_elbow     <- SMPLX[18]: left_elbow
            20,  # Mo2Cap2[6]: left_wrist     <- SMPLX[20]: left_wrist
             2,  # Mo2Cap2[7]: right_hip      <- SMPLX[2]:  right_hip
             5,  # Mo2Cap2[8]: right_knee     <- SMPLX[5]:  right_knee
             8,  # Mo2Cap2[9]: right_ankle    <- SMPLX[8]:  right_ankle
            11,  # Mo2Cap2[10]: right_foot    <- SMPLX[11]: right_foot
             1,  # Mo2Cap2[11]: left_hip      <- SMPLX[1]:  left_hip
             4,  # Mo2Cap2[12]: left_knee     <- SMPLX[4]:  left_knee
             7,  # Mo2Cap2[13]: left_ankle    <- SMPLX[7]:  left_ankle
            10,  # Mo2Cap2[14]: left_foot     <- SMPLX[10]: left_foot
        ]
        
        # 提取mo2cap2关节
        mo2cap2_joints = joints_3d[:, mo2cap2_from_smplx_mapping, :]  # (B, 15, 3)
        
        # 转换为local坐标：减去pelvis (index 0)，使根关节在原点
        # 与preprocessing完全一致
        pelvis_pos = joints_3d[:, 0:1, :]  # (B, 1, 3) 保持维度用于广播
        mo2cap2_joints = mo2cap2_joints - pelvis_pos  # (B, 15, 3)
        
        return mo2cap2_joints
    
    def extract_wholebody_joints(self, joints_3d):
        """
        从SMPLX 127个关节中提取Wholebody 55个关节
        （完全对齐preprocess_bedlam_dual_with_bbox.py的实现）
        
        包含：
        - 0-24: 身体25个关节 (pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes)
        - 25-39: 左手15个关节 (left_index/middle/pinky/ring/thumb各3个，共15个)
        - 40-54: 右手15个关节 (right_index/middle/pinky/ring/thumb各3个，共15个)
        
        总计：55个关节
        
        Args:
            joints_3d (Tensor): SMPLX joints (B, 127, 3)
        
        Returns:
            wholebody_joints (Tensor): Wholebody joints (B, 55, 3) in local coordinates
        """
        # 直接取前55个关节，SMPLX FK输出中这55个是完整的wholebody表示
        # 0-24: 身体 (25个)
        # 25-39: 左手 (15个)
        # 40-54: 右手 (15个)
        wholebody_joints = joints_3d[:, :55, :]  # (B, 55, 3)
        
        # 转换为local坐标：减去pelvis (index 0)，使根关节在原点
        # 与preprocessing完全一致
        pelvis_pos = joints_3d[:, 0:1, :]  # (B, 1, 3) 保持维度用于广播
        wholebody_joints = wholebody_joints - pelvis_pos  # (B, 55, 3)
        
        return wholebody_joints


def compute_mpjpe(pred_joints, target_joints, align_root=False):
    """
    计算Mean Per Joint Position Error (MPJPE)
    
    Args:
        pred_joints (Tensor): 预测的3D关节 (B, N, 3)
        target_joints (Tensor): GT 3D关节 (B, N, 3)
        align_root (bool): 是否对齐根关节（计算PA-MPJPE）
    
    Returns:
        mpjpe (Tensor): MPJPE值 (标量)
        per_joint_error (Tensor): 每个关节的误差 (B, N)
    """
    if align_root:
        # 对齐根关节（第0个关节通常是pelvis/root）
        pred_joints_aligned = pred_joints - pred_joints[:, :1, :]
        target_joints_aligned = target_joints - target_joints[:, :1, :]
    else:
        pred_joints_aligned = pred_joints
        target_joints_aligned = target_joints
    
    # 计算欧氏距离 (B, N)
    per_joint_error = torch.norm(
        pred_joints_aligned - target_joints_aligned, 
        dim=-1
    )
    
    # MPJPE：所有关节的平均误差
    mpjpe = per_joint_error.mean()
    
    return mpjpe, per_joint_error


def compute_pa_mpjpe(pred_joints, target_joints):
    """
    计算Procrustes-Aligned MPJPE (PA-MPJPE)
    
    使用Procrustes分析对齐预测和GT，然后计算MPJPE
    
    Args:
        pred_joints (Tensor): 预测的3D关节 (B, N, 3)
        target_joints (Tensor): GT 3D关节 (B, N, 3)
    
    Returns:
        pa_mpjpe (Tensor): PA-MPJPE值 (标量)
    """
    batch_size = pred_joints.shape[0]
    
    pa_errors = []
    
    for i in range(batch_size):
        pred = pred_joints[i].detach().cpu().numpy()  # (N, 3)
        target = target_joints[i].detach().cpu().numpy()  # (N, 3)
        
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
    
    # 转换回tensor
    pa_mpjpe = torch.tensor(
        np.mean(pa_errors), 
        dtype=torch.float32, 
        device=pred_joints.device
    )
    
    return pa_mpjpe


# 便捷函数：直接从SMPLX参数计算3D joints
def smplx_to_joints(smplx_params, smplx_fk_module, extract_mo2cap2=False, extract_wholebody=False):
    """
    从SMPLX参数字典计算3D关节（简化版）
    
    Args:
        smplx_params (dict): SMPLX参数
            - 'body_pose': (B, 63)
            - 'global_orient' or 'root_pose': (B, 3)
            - 'betas' or 'shape': (B, 10)
        smplx_fk_module (SMPLXForwardKinematics): SMPLX FK模块
        extract_mo2cap2 (bool): 是否只返回Mo2Cap2 15个关节
        extract_wholebody (bool): 是否只返回Wholebody 55个关节（优先级高于extract_mo2cap2）
    
    Returns:
        joints_3d (Tensor): 3D关节 (B, 15, 3) or (B, 55, 3) or (B, 127, 3)
    """
    # SMPLX前向（只需要body_pose, global_orient, betas）
    joints_3d = smplx_fk_module(
        body_pose=smplx_params['body_pose'],
        global_orient=smplx_params.get('root_pose', smplx_params.get('global_orient')),
        betas=smplx_params.get('shape', smplx_params.get('betas')),
    )
    
    # 提取特定关节子集（wholebody优先级高于mo2cap2）
    if extract_wholebody:
        joints_3d = smplx_fk_module.extract_wholebody_joints(joints_3d)
    elif extract_mo2cap2:
        joints_3d = smplx_fk_module.extract_mo2cap2_joints(joints_3d)
    
    return joints_3d
