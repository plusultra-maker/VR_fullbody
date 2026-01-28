#!/usr/bin/env python3
"""
BEDLAM Dual-View数据预处理脚本（含Bbox预计算和2D关节GT计算）

功能：
1. 扫描POV和3rd两个图片文件夹
2. 验证图片配对关系 (每个POV图片必须有对应的3rd图片)
3. 加载SMPLX NPZ标注
4. 使用SMPLX模型前向传播获取3D关节
5. 使用MMDetection预计算3rd view图片的bbox
6. 对bbox进行SMPLer-X风格处理（sanitize + aspect ratio + padding）
7. ⭐⭐ 计算3rd view的2D关节位置GT（基于相机投影）
8. 生成包含双视角路径、bbox和2D关节GT的PKL文件
9. 计算6D连续旋转表示（用于训练时更稳定的旋转预测）

2D关节GT计算流程（参考 HAND_CROP_REPROJECTION_GUIDE.md）：
- 从CSV文件提取渲染参数：初始化位置、Yaw旋转、相机HFOV
- 完整变换链：
  1. SMPLX FK → 3D关节（SMPLX坐标系，包含transl）
  2. SMPLX坐标系 → Unreal坐标系（交换Y和Z）
  3. 应用Yaw旋转（左手坐标系，绕Z轴）
  4. 添加初始化位置偏移 → 世界坐标
  5. 世界坐标 → 相机坐标（OpenCV约定）
  6. 透视投影 → 2D图像坐标（像素）
- 不可见关节（在相机后面或超出视野）标记为 [-1, -1]

新增功能：
- 使用Faster R-CNN检测3rd view图片中的人物bbox
- 应用SMPLer-X的bbox处理流程
- 支持bbox质量评估和可视化
- 自动处理检测失败的情况
- 提供6D连续旋转表示，避免轴角表示的不连续性问题
- ⭐⭐ 计算3rd view的2D关节位置GT，用于训练时的2D监督信号

输出PKL格式：
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.jpg',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.jpg',
            'gender': 'male' or 'female',  # ⭐⭐ 新增：从NPZ读取的性别
            
            # === 3rd View Human BBox ===
            'bbox_3rd': [x, y, w, h],                    # 处理后的bbox (XYWH, 原图坐标2560x1440)
            'bbox_3rd_raw': [x1, y1, x2, y2, score],     # 原始检测结果 (XYXY格式)
            'bbox_3rd_norm': {center_x, center_y, width, height},  # ⭐⭐ 归一化的bbox
            
            # === 3rd View Hand BBox (原图坐标，2560x1440) ===
            'left_hand_bbox_3rd': [x, y, w, h],          # 左手bbox
            'right_hand_bbox_3rd': [x, y, w, h],         # 右手bbox
            'left_hand_bbox_3rd_norm': {center_x, center_y, width, height},   # ⭐⭐ 归一化
            'right_hand_bbox_3rd_norm': {center_x, center_y, width, height},  # ⭐⭐ 归一化
            
            # === Ego View Hand BBox (像素坐标，兼容性) ===
            'bbox_ego_left_hand': [x, y, w, h],          # 像素bbox
            'bbox_ego_right_hand': [x, y, w, h],         # 像素bbox
            
            # === Ego View Hand BBox (Equidistant球面坐标) ⭐⭐⭐ ===
            'bbox_ego_left_hand_equid': {
                'theta_center': float,   # 中心theta (弧度)
                'phi_center': float,     # 中心phi (弧度)
                'delta_theta': float,    # 半角范围 (球面正方形, delta_theta=delta_phi)
                'valid': bool,
                'pixel_bbox': [x, y, w, h],
            },
            'bbox_ego_right_hand_equid': {...},          # 同上
            
            # === 可见性 (遮挡检测，像素圈15px，舍弃阈值0.25) ===
            'left_hand_visibility_3rd': float,           # 0.0-1.0
            'right_hand_visibility_3rd': float,
            'left_hand_visibility_ego': float,
            'right_hand_visibility_ego': float,
            
            # === Ego Camera Pose (GT信息) ⭐⭐⭐ ===
            'ego_camera_pose': {
                'position': (3,),             # SMPLX坐标系下的相机位置
                'rotation_w2c': (3, 3),       # World to Camera旋转矩阵
                'rotation_rotvec': (3,),      # 轴角表示
                'translation_w2c': (3,),      # World to Camera平移
            },
            
            # === 关节数据 ===
            'mo2cap2_local_joints': (15, 3),
            'smplx_body_joints': (25, 3),
            'left_hand_local_joints': (15, 3),
            'right_hand_local_joints': (15, 3),
            'wholebody_local_joints': (55, 3),
            'smplx_params': {...},
            'global_orient_6d': (6,),
            'body_pose_6d': (126,),
            
            # === 2D关节GT ===
            'joints_2d_3rd': (55, 2),   # 像素坐标，不可见关节为[-1, -1]
            'joints_2d_ego': (55, 2),   # 像素坐标，不可见关节为[-1, -1]
        },
        ...
    ]
}

6D连续旋转表示说明：
- 轴角表示在旋转角接近±π时存在不连续性问题，导致训练不稳定
- 6D连续表示使用旋转矩阵的前两列（共6个参数）
- 恢复旋转矩阵时，通过Gram-Schmidt正交化从6D表示重建完整的3x3旋转矩阵
- 优点：连续、无奇异点、训练更稳定
- 参考论文：Zhou et al. "On the Continuity of Rotation Representations in Neural Networks" (CVPR 2019)

Equidistant Hand BBox说明（theta/phi球面坐标）：
- 基于Equidistant投影模型 r = f * theta
- delta_theta = delta_phi 保证在球面上是正方形
- 后续在model的数据加载时，需要按这个theta/phi进行crop和规整化
"""

import os
import sys
import glob
import pickle
import numpy as np
import torch
import cv2
import random
from tqdm import tqdm
import argparse
from pathlib import Path
from collections import defaultdict
from scipy.spatial.transform import Rotation as R

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# Ego View 3D/2D 计算工具 (Head-Mounted Camera)
# ============================================================================

def get_head_rotation_matrix(body_pose, global_orient=None):
    """
    计算Head关节(idx 15)的全局旋转矩阵
    
    Chain: 0 (Pelvis) -> 3 (Spine1) -> 6 (Spine2) -> 9 (Spine3) -> 12 (Neck) -> 15 (Head)
    
    Args:
        body_pose: (63,) or (21, 3) numpy array - 身体关节的相对旋转(轴角)
        global_orient: (3,) numpy array - 根关节旋转. If None, assumes Identity.
    
    Returns:
        head_rot: (3, 3) numpy array - Head关节的全局旋转矩阵
    """
    # Reshape body_pose to (21, 3)
    body_pose = body_pose.reshape(-1, 3)
    
    # Indices in body_pose (Joint Index - 1)
    # Joint 3 -> Index 2
    # Joint 6 -> Index 5
    # Joint 9 -> Index 8
    # Joint 12 -> Index 11
    # Joint 15 -> Index 14
    chain_indices = [2, 5, 8, 11, 14]
    
    # Initialize with Root Rotation
    if global_orient is not None:
        current_rot = R.from_rotvec(global_orient.reshape(3)).as_matrix()
    else:
        current_rot = np.eye(3)
        
    # Multiply along the chain
    # R_global_child = R_global_parent * R_local_child
    for idx in chain_indices:
        local_rot_vec = body_pose[idx]
        local_rot_mat = R.from_rotvec(local_rot_vec).as_matrix()
        current_rot = np.dot(current_rot, local_rot_mat)
        
    return current_rot

def compute_ego_camera_extrinsics(head_pos, head_rot):
    """
    计算Ego相机的外参 (World -> Camera)
    
    相机配置:
    - 位置: Head位置 + 0.20m * Head_Z (前方)
    - 坐标系定义:
        - X_cam = Head_X (右)
        - Y_cam = Head_Z (下 in image = Forward in world)
        - Z_cam = -Head_Y (前 in camera = Down in world)
    
    Args:
        head_pos: (3,) Head关节位置
        head_rot: (3, 3) Head关节旋转矩阵
    
    Returns:
        R_w2c: (3, 3) World to Camera 旋转矩阵
        T_w2c: (3,) World to Camera 平移向量
    """
    # 1. 计算相机中心位置 (World Frame)
    # Head Z axis is head_rot[:, :, 2] (3rd column)
    head_z = head_rot[:, :, 2]
    cam_pos = head_pos + 0.20 * head_z
    
    # 2. 构建相机坐标系基向量 (在World Frame中的表示)
    # Z_cam = -Head_Y (Camera Look is Head Down)
    # User: "相机的光轴朝向是向身下也就是head Y的负方向"
    cam_z = -head_rot[:, :, 1]
    
    # Y_cam (Image Down)
    # User: "传感器是上就是head z为照片的向上方向"
    # Image Up = Head_Z => Image Down (Y_cam) = -Head_Z
    cam_y = -head_rot[:, :, 2]
    
    # X_cam (Image Right)
    # Right Handed System: X = Y x Z
    # X = (-Head_Z) x (-Head_Y) = Head_Z x Head_Y = -Head_X
    cam_x = -head_rot[:, :, 0]
    
    # 验证正交性
    # X cross Y = (-Head_X) cross (-Head_Z) = Head_X cross Head_Z = -Head_Y = Z_cam. Correct.
    
    # R_c2w (Camera to World) = [cam_x, cam_y, cam_z]
    # cam_x: (N, 3)
    R_c2w = np.stack([cam_x, cam_y, cam_z], axis=-1) # (N, 3, 3)
    
    # R_w2c = R_c2w.T (Transpose last two dims)
    R_w2c = np.transpose(R_c2w, (0, 2, 1)) # (N, 3, 3)
    
    # T_w2c = -R_w2c @ cam_pos
    # cam_pos: (N, 3) -> (N, 3, 1)
    cam_pos_expanded = np.expand_dims(cam_pos, axis=-1)
    t_w2c = -np.matmul(R_w2c, cam_pos_expanded) # (N, 3, 1)
    
    return R_w2c, t_w2c.squeeze(-1) # (N, 3, 3), (N, 3)

# ============================================================================
# Equidistant投影模型（无需查找表）
# ============================================================================
# Equidistant projection: r = f * theta
# 简单的线性关系，无需像FOV模型那样使用查找表

# 下面的FOV相关代码已废弃，保留仅为兼容性（未使用）
_FOV_LOOKUP_THETA = None
_FOV_LOOKUP_RD = None
_FOV_K = 1.0 / (4 * np.tan(0.5)**2)  # ≈ 0.8377 for w=1.0

def _init_fov_lookup_table(n_points=1000):
    """初始化FOV模型的theta->rd查找表"""
    global _FOV_LOOKUP_THETA, _FOV_LOOKUP_RD
    
    rd_max = 1.6  # 对应约92度
    rd_table = np.linspace(0, rd_max, n_points)
    theta_table = np.zeros_like(rd_table)
    
    for i, rd in enumerate(rd_table):
        if rd < 1e-10:
            theta_table[i] = 0.0
        else:
            sin_rd = np.sin(rd)
            cos_rd = np.cos(rd)
            norm_sq = 1 + (_FOV_K - 1) * sin_rd**2
            Ps_z_norm = cos_rd / np.sqrt(norm_sq)
            theta_table[i] = np.arccos(np.clip(Ps_z_norm, -1, 1))
    
    _FOV_LOOKUP_THETA = theta_table
    _FOV_LOOKUP_RD = rd_table

def project_fisheye_ego(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """
    Fisheye projection using Equidistant model for Ego Camera.
    
    ⭐⭐ MODIFIED: Now uses Equidistant projection (r = f * theta)
    This matches images generated by:
    1. convert_fov_to_equidistant.py (converted from FOV)
    2. cubemap_to_equidistant_fisheye.py (direct from cubemap)
    
    Equidistant Model:
    - r = f * theta (linear relationship)
    - Simple and differentiable
    - 180° FOV when theta <= π/2
    
    Args:
        joints_cam: (N, 3) Camera coordinates (X=Right, Y=Down, Z=Forward)
        img_w, img_h: Image dimensions (default 1024x1024)
        f: Focal length (default 326.0)
    
    Returns:
        pixels: (N, 2) Pixel coordinates, invalid points marked as [-1, -1]
    """
    x_opt = joints_cam[:, 0]
    y_opt = joints_cam[:, 1]
    z_opt = joints_cam[:, 2]
    
    # r_3d: Distance to optical center
    r_3d = np.sqrt(x_opt**2 + y_opt**2 + z_opt**2)
    safe_r = np.maximum(r_3d, 1e-10)
    
    # theta: Angle with optical axis (Z)
    cos_theta = z_opt / safe_r
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    
    # phi: Azimuth angle on image plane
    phi = np.arctan2(y_opt, x_opt)
    
    # ⭐ Equidistant Model: r = f * theta (直接线性关系)
    r_2d = f * theta
    
    # Polar to Cartesian
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # Visibility check: in front AND within FOV 180
    is_valid = (z_opt > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels

def project_pinhole_ego(joints_cam, hfov_deg=90, img_w=1024, img_h=1024):
    """
    简单的针孔投影 (用于验证坐标系)
    
    Args:
        joints_cam: (N, 3) 关节在相机坐标系下的位置
        hfov_deg: 水平视场角
        img_w, img_h: 图像尺寸
        
    Returns:
        joints_2d: (N, 2) 像素坐标
    """
    focal_length = (img_w / 2.0) / np.tan(np.radians(hfov_deg / 2.0))
    
    joints_2d = np.full((joints_cam.shape[0], 2), -1.0, dtype=np.float32)
    
    for i in range(joints_cam.shape[0]):
        x, y, z = joints_cam[i]
        
        if z <= 0.01: # Behind camera or too close
            continue
            
        u = (x / z) * focal_length + img_w / 2.0
        v = (y / z) * focal_length + img_h / 2.0
        
        if 0 <= u < img_w and 0 <= v < img_h:
            joints_2d[i] = [u, v]
            
    return joints_2d


# ============================================================================
# Equidistant Fisheye Hand BBox 计算工具（基于theta/phi）
# ============================================================================

def pixel_to_theta_phi(u, v, img_w=1024, img_h=1024, f=326.0):
    """
    将像素坐标转换为Equidistant鱼眼的theta和phi（球面坐标）
    
    Equidistant Model: r = f * theta
    逆运算: theta = r / f
    
    Args:
        u, v: 像素坐标
        img_w, img_h: 图像尺寸
        f: 焦距
    
    Returns:
        theta: 与光轴的夹角（弧度），范围[0, π/2]
        phi: 方位角（弧度），范围[-π, π]
    """
    cx, cy = img_w / 2.0, img_h / 2.0
    dx = u - cx
    dy = v - cy
    r = np.sqrt(dx**2 + dy**2)
    
    theta = r / f  # Equidistant: theta = r / f
    phi = np.arctan2(dy, dx)  # 方位角
    
    return theta, phi


def theta_phi_to_pixel(theta, phi, img_w=1024, img_h=1024, f=326.0):
    """
    将theta/phi（球面坐标）转换为像素坐标
    
    Args:
        theta: 与光轴的夹角（弧度）
        phi: 方位角（弧度）
        img_w, img_h: 图像尺寸
        f: 焦距
    
    Returns:
        u, v: 像素坐标
    """
    cx, cy = img_w / 2.0, img_h / 2.0
    r = f * theta  # Equidistant: r = f * theta
    u = cx + r * np.cos(phi)
    v = cy + r * np.sin(phi)
    return u, v


def compute_equidistant_hand_bbox(wrist_2d, finger_joints_2d, img_w=1024, img_h=1024, f=326.0, expansion_ratio=1.5):
    """
    基于Equidistant投影计算手部BBox（修正版：使用平行于半径的直线 + 同心圆）
    
    ⭐⭐⭐ 核心几何逻辑（修正后）：
    
    原问题：使用径向边界(theta) + 经度边界(phi)定义bbox，在极点附近会导致
    球面上的形状是梯形而非正方形（因为经度弧长在极点附近收缩）。
    
    新方案：
    1. 计算joints的质心，确定从图像中心到质心的半径方向 (phi_center)
    2. **左右边界**：两条平行于这条半径的直线（距离半径线为±d_half像素）
       → 在球面上对应两个大圆的切割，定义经度方向的边界
    3. **上下边界**：两个同心圆（半径为r_center ± delta_r像素）
       → 在球面上对应纬度圈，定义纬度方向的边界
    4. 为了让球面上接近正方形：保证像素尺寸 delta_r ≈ d_half
       → 因为在Equidistant投影中，像素距离近似等比于球面弧长
    
    在图像上，这个bbox区域被：
    - 两条直线（平行于半径，定义左右）
    - 两个圆弧（同心圆的一部分，定义上下）
    所围成。
    
    Crop规整化时：
    - 输出正方形图像
    - 上方向 = 沿半径向外的方向（远离图像中心）
    - 左右方向 = 垂直于半径的方向
    
    Args:
        wrist_2d: (2,) [u, v] 手腕像素坐标
        finger_joints_2d: (N, 2) 手指关节像素坐标
        img_w, img_h: 图像尺寸
        f: 焦距（Equidistant模型）
        expansion_ratio: 扩展比例（默认1.5）
    
    Returns:
        dict: {
            'theta_center': float,    # 中心点的theta（极角，弧度）
            'phi_center': float,      # 中心点的phi（方位角，也是半径方向）
            'delta_theta': float,     # 半尺寸（弧度，对应像素距离/f）
            'delta_pixel': float,     # 半尺寸（像素）
            'valid': bool,            # 是否有效
            'pixel_bbox': [x, y, w, h],  # 用于可视化的像素BBox（包围盒）
        }
        如果无效则返回None
    """
    if wrist_2d[0] < 0 or wrist_2d[1] < 0:
        return None
    
    cx, cy = img_w / 2.0, img_h / 2.0
    
    # 收集所有有效的2D点
    valid_points = []
    if wrist_2d[0] >= 0 and wrist_2d[1] >= 0:
        valid_points.append(wrist_2d)
    for j in finger_joints_2d:
        if j[0] >= 0 and j[1] >= 0:
            valid_points.append(j)
    
    if len(valid_points) < 1:
        return None
    
    valid_points = np.array(valid_points)
    
    # ========================================
    # Step 1: 计算质心，确定半径方向
    # ========================================
    centroid = np.mean(valid_points, axis=0)
    
    # 计算半径方向（从图像中心到质心）
    dx = centroid[0] - cx
    dy = centroid[1] - cy
    r_centroid = np.sqrt(dx**2 + dy**2)
    
    if r_centroid < 1e-6:
        # 质心几乎在图像中心，使用默认方向（向上）
        phi_radius = -np.pi / 2  # 指向图像上方
    else:
        phi_radius = np.arctan2(dy, dx)  # 半径方向的角度
    
    # 半径方向的单位向量
    rad_dir = np.array([np.cos(phi_radius), np.sin(phi_radius)])
    # 垂直于半径方向的单位向量（向左为正）
    perp_dir = np.array([-np.sin(phi_radius), np.cos(phi_radius)])
    
    # ========================================
    # Step 2: 计算每个点的径向和横向分量
    # ========================================
    # 每个点相对于图像中心的位置
    rel_points = valid_points - np.array([cx, cy])
    
    # 沿半径方向的分量（径向距离，正值表示远离中心）
    radial_dist = np.dot(rel_points, rad_dir)
    
    # 垂直于半径方向的分量（横向距离，正值表示向左）
    perp_dist = np.dot(rel_points, perp_dir)
    
    # ========================================
    # Step 3: 找到边界
    # ========================================
    r_min = np.min(radial_dist)  # 最内侧（靠近中心）
    r_max = np.max(radial_dist)  # 最外侧（远离中心）
    d_left = np.min(perp_dist)   # 最左侧（负值）
    d_right = np.max(perp_dist)  # 最右侧（正值）
    
    # ========================================
    # Step 4: 计算中心和尺寸
    # ========================================
    # 径向中心（沿半径方向的距离，相对于图像中心）
    r_center = (r_min + r_max) / 2.0
    
    # 径向半尺寸
    delta_radial = (r_max - r_min) / 2.0
    
    # 横向半尺寸（保持关于半径线对称）
    delta_perp = max(abs(d_left), abs(d_right))
    
    # ========================================
    # Step 5: 调整使球面上接近正方形（考虑cos(theta)压缩）
    # ========================================
    # ⭐⭐⭐ 关键修正：考虑等距投影的cos(theta)压缩比
    # 
    # 在球面上要得到正方形，在投影平面上需要满足：
    # 宽（横向，垂直于半径）/ 长（径向）= 1 / cos(theta_center)
    # 
    # 原因：
    # - 径向在投影时保持线性：平面距离 = f * theta
    # - 横向在theta处存在cos(theta)的局部压缩
    # - 因此需要在平面上放大径向，使得反投影回球面时长宽比为1:1
    
    # 计算theta_center（用于压缩比）
    theta_center_rad = r_center / f
    cos_theta = np.cos(theta_center_rad)
    
    # 避免除零和数值不稳定（但允许较小的cos_theta值）
    cos_theta = max(cos_theta, 0.01)  # 最小0.01，对应theta≈89.4度
    
    # 径向需要的像素长度（考虑压缩比）
    # 为了在球面上是正方形：delta_radial_on_sphere = delta_perp_on_sphere
    # 在投影平面上：delta_radial_needed = delta_perp * cos(theta)
    delta_radial_needed = delta_perp * cos_theta
    
    # 先应用扩展比例到横向和径向的实际测量值
    delta_radial_measured = delta_radial * expansion_ratio
    delta_perp_measured = delta_perp * expansion_ratio
    
    # 根据cos(theta)计算所需的径向长度
    delta_radial_for_square = delta_perp_measured * cos_theta
    
    # 取两者的最大值以确保包含所有点
    delta_pixel_radial = max(delta_radial_measured, delta_radial_for_square)
    delta_pixel_perp = delta_perp_measured
    
    # 最小尺寸限制
    delta_pixel_perp = max(delta_pixel_perp, 20.0)
    delta_pixel_radial = max(delta_pixel_radial, 20.0 * cos_theta)  # 径向也要考虑比例
    
    # ========================================
    # Step 6: 计算中心点的theta和phi
    # ========================================
    # 中心点在图像上的位置
    center_u = cx + r_center * np.cos(phi_radius)
    center_v = cy + r_center * np.sin(phi_radius)
    
    # 中心点的theta（从图像中心的距离转换为角度）
    r_center_abs = np.sqrt((center_u - cx)**2 + (center_v - cy)**2)
    theta_center = r_center_abs / f
    
    # 中心点的phi（半径方向）
    phi_center = phi_radius
    
    # delta_theta（径向像素尺寸转换为角度尺寸）
    delta_theta = delta_pixel_radial / f
    
    # ========================================
    # Step 7: 边界检查
    # ========================================
    # 确保不超出FOV (180度，theta <= π/2)
    if theta_center + delta_theta > np.pi / 2:
        delta_theta = np.pi / 2 - theta_center - 0.01
        delta_pixel_radial = delta_theta * f
        if delta_theta < 0.02:  # 太小了
            return None
    
    # 确保不进入theta < 0的区域（极点）
    if r_center - delta_pixel_radial < 0:
        # 调整中心使得bbox不越过极点
        delta_pixel_radial = min(delta_pixel_radial, r_center - 5)  # 至少离极点5像素
        if delta_pixel_radial < 20:
            return None
        delta_theta = delta_pixel_radial / f
    
    # ========================================
    # Step 8: 计算用于可视化的像素BBox（包围盒）
    # ========================================
    # 四个角点（使用新的坐标系）
    corners_u = []
    corners_v = []
    for dr in [-delta_pixel_radial, delta_pixel_radial]:  # 径向偏移
        for dp in [-delta_pixel_perp, delta_pixel_perp]:  # 横向偏移
            # 从图像中心出发，先沿半径方向移动(r_center + dr)，再沿垂直方向移动dp
            u = cx + (r_center + dr) * np.cos(phi_radius) + dp * (-np.sin(phi_radius))
            v = cy + (r_center + dr) * np.sin(phi_radius) + dp * np.cos(phi_radius)
            corners_u.append(u)
            corners_v.append(v)
    
    pixel_bbox = np.array([
        min(corners_u),
        min(corners_v),
        max(corners_u) - min(corners_u),
        max(corners_v) - min(corners_v)
    ], dtype=np.float32)
    
    # 边界检查
    pixel_bbox[0] = max(0, pixel_bbox[0])
    pixel_bbox[1] = max(0, pixel_bbox[1])
    if pixel_bbox[0] + pixel_bbox[2] > img_w:
        pixel_bbox[2] = img_w - pixel_bbox[0]
    if pixel_bbox[1] + pixel_bbox[3] > img_h:
        pixel_bbox[3] = img_h - pixel_bbox[1]
    
    # ⭐⭐ valid字段：表示手是否在视野内（至少有一些关节可见）
    # 如果没有有效关节（都在视野外），则valid=False
    # visibility已经单独保存在pkl的*_hand_visibility_*字段中
    num_valid_joints = len(valid_points)
    is_valid = num_valid_joints > 0  # 至少有一个关节在视野内
    
    return {
        'theta_center': float(theta_center),
        'phi_center': float(phi_center),
        'delta_theta': float(delta_theta),
        'delta_pixel_radial': float(delta_pixel_radial),  # ⭐ 径向像素尺寸
        'delta_pixel_perp': float(delta_pixel_perp),      # ⭐ 横向像素尺寸  
        'r_center': float(r_center),                      # ⭐ 径向中心距离
        'cos_theta': float(cos_theta),                    # ⭐ cos(theta)压缩比
        'valid': is_valid,                                # ⭐⭐ 是否在视野内（有有效关节）
        'pixel_bbox': pixel_bbox,
    }


def normalize_bbox_3rd(bbox_xywh, orig_img_w=2560, orig_img_h=1440):
    """
    归一化3rd view的human bbox
    
    Args:
        bbox_xywh: [x, y, w, h] 像素坐标
        orig_img_w, orig_img_h: 原图分辨率（3rd view原图是2560x1440）
    
    Returns:
        dict: {
            'center_x': float,  # 归一化的中心x (0-1)
            'center_y': float,  # 归一化的中心y (0-1)
            'width': float,     # 归一化的宽度 (0-1)
            'height': float,    # 归一化的高度 (0-1)
        }
    """
    if bbox_xywh is None:
        return None
    
    x, y, w, h = bbox_xywh
    center_x = (x + w / 2.0) / orig_img_w
    center_y = (y + h / 2.0) / orig_img_h
    width = w / orig_img_w
    height = h / orig_img_h
    
    return {
        'center_x': float(center_x),
        'center_y': float(center_y),
        'width': float(width),
        'height': float(height),
    }


def normalize_hand_bbox_3rd(bbox_xywh, orig_img_w=2560, orig_img_h=1440):
    """
    归一化3rd view的hand bbox到原图坐标
    
    注意：如果输入的bbox是基于crop图的，需要先转换为原图坐标
    
    Args:
        bbox_xywh: [x, y, w, h] 原图像素坐标
        orig_img_w, orig_img_h: 原图分辨率
    
    Returns:
        dict: 与normalize_bbox_3rd相同格式
    """
    return normalize_bbox_3rd(bbox_xywh, orig_img_w, orig_img_h)


def compute_hand_visibility(
    vertices,           # (10475, 3) - ⭐ 3rd view用世界坐标系
    joints_3d,          # (127, 3) - ⭐ 3rd view用世界坐标系
    # 3rd View Params
    init_position,      # (3,) - ⭐ 设为None，不再需要
    init_yaw,           # float - ⭐ 设为None，不再需要
    camera_hfov,        # float
    R_yaw_inv,          # ⭐ 设为None，不再需要
    transl,             # ⭐ 设为None，不再需要
    # Ego View Params
    R_w2c_ego,          # (3, 3)
    T_w2c_ego,          # (3,)
    ego_img_w, ego_img_h,
    # ⭐⭐ 新增：Ego view单独的数据（SMPLX坐标系）
    vertices_ego=None,  # (10475, 3) - Ego view用SMPLX坐标系
    joints_3d_ego=None, # (127, 3) - Ego view用SMPLX坐标系
    # Config
    sample_ratio=1.0,   # ⭐⭐ 修改为100%采样（用户要求更准确的visibility检测）
    dist_thresh_2d=8.0,  # ⭐⭐ 降低到8像素（用户要求：更严格）
    depth_thresh=0.15,   # meters (15cm) ⭐⭐ 放宽到15cm（用户要求）
    # 3rd View Image Params
    third_img_w=1280,
    third_img_h=720,
    third_crop_bbox=None # [x, y, w, h] in global coords (for cropped inputs)
):
    """
    Compute visibility ratio for hands in both views.
    
    ⭐⭐ 重要修改：
    - 3rd view: 使用vertices和joints_3d（世界坐标系）
    - Ego view: 使用vertices_ego和joints_3d_ego（SMPLX坐标系，如果提供的话）
    
    Occlusion Logic:
    - Sample 10% of vertices.
    - For each hand joint (Wrist + 15 fingers):
        - Check if ANY vertex is within 10 pixels in 2D AND 8cm closer in depth.
        - If yes, joint is occluded.
    - Visibility = (Visible Joints) / (Total Valid Joints)
    """
    # ⭐ Ego view默认使用传入的vertices/joints_3d，除非单独提供了ego数据
    if vertices_ego is None:
        vertices_ego = vertices
    if joints_3d_ego is None:
        joints_3d_ego = joints_3d
    
    # 1. Sample vertices (for 3rd view)
    num_verts = vertices.shape[0]
    num_samples = int(num_verts * sample_ratio)
    # Use fixed seed for reproducibility per frame (optional, but good for debug)
    # np.random.seed(42) 
    sample_indices = np.random.choice(num_verts, num_samples, replace=False)
    sampled_verts = vertices[sample_indices]
    
    # Define hand joints indices (SMPLX)
    # Left Hand: Wrist(20) + 15 fingers (25-39)
    # Right Hand: Wrist(21) + 15 fingers (40-54)
    left_hand_indices = [20] + list(range(25, 40))
    right_hand_indices = [21] + list(range(40, 55))
    
    # =========================================================
    # 3rd View Visibility
    # =========================================================
    vis_3rd = {'left': 0.0, 'right': 0.0}
    mask_3rd = {} # Store per-joint visibility (True=Visible)
    
    # ⭐⭐ 修改：现在vertices和joints_3d已经在世界坐标系，直接使用
    if camera_hfov is not None:
        try:
            # ⭐ 直接使用世界坐标系的vertices和joints，不需要额外变换
            # Camera Coords
            camera_pos_3rd = np.array([0.0, 0.0, 1.00])
            verts_cam = world_to_camera_coords_3rd(sampled_verts, camera_pos_3rd)
            joints_cam = world_to_camera_coords_3rd(joints_3d, camera_pos_3rd)
            
            # 2D Projection
            verts_2d = project_camera_to_image_3rd(verts_cam, camera_hfov, third_img_w, third_img_h)
            joints_2d = project_camera_to_image_3rd(joints_cam, camera_hfov, third_img_w, third_img_h)
            
            # Check Occlusion
            for hand_name, indices in [('left', left_hand_indices), ('right', right_hand_indices)]:
                visible_count = 0
                total_count = 0
                mask_3rd[hand_name] = {}
                
                for j_idx in indices:
                    j_2d = joints_2d[j_idx]
                    j_z = joints_cam[j_idx, 2] # Depth
                    
                    # Skip if joint itself is invalid (behind camera or out of view)
                    if j_2d[0] == -1:
                        mask_3rd[hand_name][j_idx] = False # Invalid is treated as not visible
                        continue
                    
                    # ⭐ Logic for cropped inputs: Check if joint is inside the crop
                    if third_crop_bbox is not None:
                        bx, by, bw, bh = third_crop_bbox
                        if not (bx <= j_2d[0] < bx + bw and by <= j_2d[1] < by + bh):
                            mask_3rd[hand_name][j_idx] = False
                            continue
                    
                    total_count += 1
                    
                    # Check against all sampled vertices
                    # Condition: dist_2d < 10px AND v_z < j_z - 0.08
                    
                    # Filter valid vertices (z > 0)
                    valid_mask = verts_2d[:, 0] != -1
                    v_2d_valid = verts_2d[valid_mask]
                    v_z_valid = verts_cam[valid_mask, 2]
                    
                    # Distance check
                    dists = np.linalg.norm(v_2d_valid - j_2d, axis=1)
                    
                    # Depth check (vertex is closer by at least depth_thresh)
                    # v_z < j_z - depth_thresh
                    closer_mask = v_z_valid < (j_z - depth_thresh)
                    
                    # Occluded if ANY vertex satisfies both
                    is_occluded = np.any((dists < dist_thresh_2d) & closer_mask)
                    
                    if not is_occluded:
                        visible_count += 1
                        mask_3rd[hand_name][j_idx] = True
                    else:
                        mask_3rd[hand_name][j_idx] = False
                
                if total_count > 0:
                    vis_3rd[hand_name] = visible_count / total_count
                else:
                    vis_3rd[hand_name] = 0.0 # If no joints in view, assume 0 visibility? Or 1? 0 seems safer.
        except Exception as e:
            print(f"Error in 3rd view visibility: {e}")

    # =========================================================
    # Ego View Visibility
    # =========================================================
    vis_ego = {'left': 0.0, 'right': 0.0}
    mask_ego = {}
    
    if R_w2c_ego is not None:
        try:
            # ⭐⭐ 使用单独的ego数据（SMPLX坐标系）
            # Sample vertices for ego view
            num_verts_ego = vertices_ego.shape[0]
            num_samples_ego = int(num_verts_ego * sample_ratio)
            sample_indices_ego = np.random.choice(num_verts_ego, num_samples_ego, replace=False)
            sampled_verts_ego = vertices_ego[sample_indices_ego]
            
            # Transform to Camera Frame (使用SMPLX坐标系下的数据)
            # Vertices
            verts_cam_ego = np.dot(sampled_verts_ego, R_w2c_ego.T) + T_w2c_ego
            # Joints
            joints_cam_ego = np.dot(joints_3d_ego, R_w2c_ego.T) + T_w2c_ego
            
            # Project to 2D (Fisheye)
            verts_2d_ego = project_fisheye_ego(verts_cam_ego, img_w=ego_img_w, img_h=ego_img_h)
            joints_2d_ego = project_fisheye_ego(joints_cam_ego, img_w=ego_img_w, img_h=ego_img_h)
            
            # Check Occlusion
            for hand_name, indices in [('left', left_hand_indices), ('right', right_hand_indices)]:
                visible_count = 0
                total_count = 0
                mask_ego[hand_name] = {}
                
                for j_idx in indices:
                    j_2d = joints_2d_ego[j_idx]
                    j_z = joints_cam_ego[j_idx, 2] # Depth (Z in optical frame)
                    
                    if j_2d[0] == -1:
                        mask_ego[hand_name][j_idx] = False
                        continue
                    
                    total_count += 1
                    
                    # Filter valid vertices
                    valid_mask = verts_2d_ego[:, 0] != -1
                    v_2d_valid = verts_2d_ego[valid_mask]
                    v_z_valid = verts_cam_ego[valid_mask, 2]
                    
                    # Distance check
                    dists = np.linalg.norm(v_2d_valid - j_2d, axis=1)
                    
                    # Depth check
                    closer_mask = v_z_valid < (j_z - depth_thresh)
                    
                    is_occluded = np.any((dists < dist_thresh_2d) & closer_mask)
                    
                    if not is_occluded:
                        visible_count += 1
                        mask_ego[hand_name][j_idx] = True
                    else:
                        mask_ego[hand_name][j_idx] = False
                
                if total_count > 0:
                    vis_ego[hand_name] = visible_count / total_count
                else:
                    vis_ego[hand_name] = 0.0
        except Exception as e:
            print(f"Error in Ego view visibility: {e}")

    return vis_3rd, vis_ego, mask_3rd, mask_ego

# ============================================================================
# Bbox处理工具函数（基于SMPLer-X实现）
# ============================================================================

def sanitize_bbox(bbox, img_width, img_height):
    """
    边界检查：确保bbox在图像范围内
    
    Args:
        bbox: [x, y, w, h] (XYWH格式)
        img_width: 图像宽度
        img_height: 图像高度
    
    Returns:
        bbox: [x, y, w, h] 或 None（如果无效）
    """
    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    
    # 检查边界
    x1 = np.max((0, x))
    y1 = np.max((0, y))
    x2 = np.min((img_width - 1, x1 + np.max((0, w - 1))))
    y2 = np.min((img_height - 1, y1 + np.max((0, h - 1))))
    
    # 检查有效性
    if w <= 0 or h <= 0:
        return None
    if x2 < x1 or y2 < y1:
        return None
    
    # 更新bbox
    bbox[0] = x1
    bbox[1] = y1
    bbox[2] = x2 - x1
    bbox[3] = y2 - y1
    
    return bbox


def process_bbox(bbox, img_width, img_height, ratio=1.25, aspect_ratio=0.75):
    """
    SMPLer-X风格的bbox处理
    
    步骤：
    1. 边界检查 (sanitize)
    2. 保持宽高比 (aspect ratio = width/height = 192/256 = 0.75)
    3. 扩展bbox (默认1.25倍)
    
    Args:
        bbox: [x, y, w, h] (XYWH格式)
        img_width: 图像宽度
        img_height: 图像高度
        ratio: 扩展比例，默认1.25
        aspect_ratio: 目标宽高比 (width/height)，默认0.75
    
    Returns:
        bbox: [x, y, w, h] 或 None
    """
    # Step 1: 边界检查
    bbox = sanitize_bbox(bbox.copy(), img_width, img_height)
    if bbox is None:
        return None
    
    # Step 2: 保持宽高比
    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    c_x = x + w / 2.
    c_y = y + h / 2.
    
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    
    # Step 3: 扩展bbox
    bbox[2] = w * ratio
    bbox[3] = h * ratio
    bbox[0] = c_x - bbox[2] / 2.
    bbox[1] = c_y - bbox[3] / 2.
    
    return bbox


def assess_bbox_quality(bbox, img_shape, min_size=50, max_size_ratio=0.9):
    """
    评估bbox质量
    
    Args:
        bbox: [x, y, w, h]
        img_shape: (height, width)
        min_size: 最小bbox尺寸（像素）
        max_size_ratio: 最大面积比例
    
    Returns:
        score: 0-1的质量分数
    """
    if bbox is None:
        return 0.0
    
    x, y, w, h = bbox
    img_h, img_w = img_shape[:2]
    
    # 检查尺寸
    if w < min_size or h < min_size:
        return 0.0
    
    # 检查面积比例
    area_ratio = (w * h) / (img_w * img_h)
    if area_ratio > max_size_ratio:
        return 0.5  # 太大可能不准确
    
    # 检查位置（中心位置得分高）
    center_x = x + w / 2
    center_y = y + h / 2
    
    center_x_ratio = abs(center_x - img_w / 2) / (img_w / 2)
    center_y_ratio = abs(center_y - img_h / 2) / (img_h / 2)
    
    center_score = 1.0 - (center_x_ratio + center_y_ratio) / 2 * 0.3
    
    return max(0.0, min(1.0, center_score))


# ============================================================================
# 2D Reprojection 工具函数（用于计算3rd view的2D关节位置GT）
# ============================================================================

def smplx_to_unreal_coords(pos_smplx):
    """
    将SMPLX坐标系的位置转换为Unreal坐标系
    
    SMPLX坐标系: X=右, Y=上, Z=前
    Unreal坐标系: X=右, Y=前, Z=上
    
    坐标变换: x'=x, y'=z, z'=y (交换Y和Z)
    
    Args:
        pos_smplx: (3,) 或 (N, 3) numpy array, SMPLX坐标系位置（单位：米）
    
    Returns:
        pos_unreal: (3,) 或 (N, 3) numpy array, Unreal坐标系位置（单位：米）
    """
    if pos_smplx.ndim == 1:
        # 单个点 (3,)
        x_unreal = pos_smplx[0]  # X保持不变
        y_unreal = pos_smplx[2]  # Z_smplx → Y_unreal (前)
        z_unreal = pos_smplx[1]  # Y_smplx → Z_unreal (上)
        return np.array([x_unreal, y_unreal, z_unreal])
    else:
        # 多个点 (N, 3)
        pos_unreal = pos_smplx.copy()
        pos_unreal[:, 1] = pos_smplx[:, 2]  # Y ← Z
        pos_unreal[:, 2] = pos_smplx[:, 1]  # Z ← Y
        return pos_unreal


def apply_yaw_rotation_lefthand(positions, yaw_degrees):
    """
    应用Yaw旋转（左手坐标系，绕Z轴旋转）
    
    Unreal使用左手坐标系，Yaw为绕Z轴的左手旋转（俯视顺时针为正）
    
    Args:
        positions: (3,) 或 (N, 3) numpy array, Unreal坐标系位置
        yaw_degrees: float, Yaw角度（度数，左手旋转）
    
    Returns:
        rotated_positions: (3,) 或 (N, 3) numpy array, 旋转后的位置
    """
    # 将角度转换为弧度
    yaw_rad = np.radians(yaw_degrees)
    
    # 左手坐标系绕Z轴的旋转矩阵
    # 注意：与右手坐标系符号相反
    R_z_lefthand = np.array([
        [np.cos(yaw_rad),  -np.sin(yaw_rad), 0],
        [np.sin(yaw_rad), np.cos(yaw_rad), 0],
        [0,                0,               1]
    ])
    
    if positions.ndim == 1:
        # 单个点 (3,)
        return R_z_lefthand @ positions
    else:
        # 多个点 (N, 3)
        return (R_z_lefthand @ positions.T).T


def compute_3rd_view_world_coords(joints_smplx, init_position, init_yaw):
    """
    计算3rd view中每个关节在世界坐标系中的位置
    
    完整变换流程（参考 HAND_CROP_REPROJECTION_GUIDE.md 第1.4节）:
    1. SMPLX坐标系 → Unreal坐标系 (交换Y和Z)
    2. 应用Yaw旋转 (左手坐标系，绕Z轴)
    3. 添加初始化位置偏移
    
    Args:
        joints_smplx: (55, 3) numpy array, SMPLX坐标系中的关节位置（包含transl）
        init_position: (3,) numpy array, 初始化位置 [init_x, init_y, init_z]（Unreal坐标系，单位：米）
        init_yaw: float, 初始化Yaw角度（度数）
    
    Returns:
        joints_world: (55, 3) numpy array, 世界坐标系中的关节位置（Unreal坐标系，单位：米）
    """
    # 步骤1: SMPLX坐标系 → Unreal坐标系
    joints_unreal = smplx_to_unreal_coords(joints_smplx)  # (55, 3)
    
    # 步骤2: 应用Yaw旋转
    joints_rotated = apply_yaw_rotation_lefthand(joints_unreal, init_yaw)  # (55, 3)
    
    # 步骤3: 添加初始化位置偏移
    joints_world = joints_rotated + init_position  # 广播加法，(55, 3)
    
    return joints_world


def world_to_camera_coords_3rd(joints_world, camera_pos_3rd=np.array([0.0, 0.0, 1.00])):
    """
    将世界坐标转换为3rd view相机坐标系
    
    相机坐标系（OpenCV约定）: X=右, Y=下, Z=前(深度)
    Unreal世界坐标系: X=右, Y=前, Z=上
    
    坐标轴映射:
    - X_cam = X_world (右)
    - Y_cam = -Z_world (下)
    - Z_cam = Y_world (前/深度)
    
    Args:
        joints_world: (55, 3) numpy array, 世界坐标系位置（单位：米）
        camera_pos_3rd: (3,) numpy array, 相机位置 [X, Y, Z]（单位：米，默认 [0, 0, 1.00]）
    
    Returns:
        joints_camera: (55, 3) numpy array, 相机坐标系位置（单位：米）
    """
    # 平移到相机中心
    pos_cam_unreal = joints_world - camera_pos_3rd  # (55, 3)
    
    # 坐标轴映射 (Unreal → OpenCV相机系)
    # Unreal: X=前, Y=右, Z=上
    # Camera: X=右, Y=下, Z=前
    joints_camera = np.zeros_like(pos_cam_unreal)
    joints_camera[:, 0] = pos_cam_unreal[:, 1]   # X_cam = Y_unreal (右)
    joints_camera[:, 1] = -pos_cam_unreal[:, 2]  # Y_cam = -Z_unreal (下)
    joints_camera[:, 2] = pos_cam_unreal[:, 0]   # Z_cam = X_unreal (前/深度)
    
    return joints_camera


def project_camera_to_image_3rd(joints_camera, camera_hfov, image_width=1280, image_height=720):
    """
    将相机坐标系的3D点投影到2D图像坐标
    
    参考 HAND_CROP_REPROJECTION_GUIDE.md 第3.1节的渲染参数:
    - 分辨率: 1280×720
    - 传感器宽度: 24mm (Unreal CineCamera默认)
    - 焦距: 从HFOV计算
    
    投影公式（针孔相机模型）:
    1. 计算归一化坐标: x_norm = X_cam / Z_cam, y_norm = Y_cam / Z_cam
    2. 转换为像素坐标: 
       pixel_x = (x_norm * focal_length / sensor_width + 0.5) * image_width
       pixel_y = (y_norm * focal_length / sensor_height + 0.5) * image_height
    
    Args:
        joints_camera: (55, 3) numpy array, 相机坐标系位置 [X, Y, Z]（单位：米）
        camera_hfov: float, 水平视场角（度数）
        image_width: int, 图像宽度（像素）
        image_height: int, 图像高度（像素）
    
    Returns:
        joints_2d: (55, 2) numpy array, 2D像素坐标 [u, v]
                   如果关节在相机后面或超出视野，对应位置为 [-1, -1]
    """
    # 计算焦距（从HFOV）
    sensor_width = 24.0  # mm (Unreal CineCamera默认)
    hfov_rad = np.radians(camera_hfov)
    focal_length = sensor_width / (2.0 * np.tan(hfov_rad / 2.0))  # mm
    
    # 计算传感器高度（保持纵横比）
    sensor_height = sensor_width * image_height / image_width  # mm
    
    # 初始化2D坐标数组
    joints_2d = np.full((joints_camera.shape[0], 2), -1.0, dtype=np.float32)
    
    # 对每个关节进行投影
    for i in range(joints_camera.shape[0]):
        x_cam = joints_camera[i, 0]  # 米
        y_cam = joints_camera[i, 1]  # 米
        z_cam = joints_camera[i, 2]  # 米（深度）
        
        # 检查深度（关节是否在相机前面）
        if z_cam <= 0:
            continue  # 关节在相机后面，保持 [-1, -1]
        
        # 归一化坐标
        x_norm = x_cam / z_cam
        y_norm = y_cam / z_cam
        
        # 转换为像素坐标
        pixel_x = (x_norm * focal_length / sensor_width + 0.5) * image_width
        pixel_y = (y_norm * focal_length / sensor_height + 0.5) * image_height
        
        # 检查是否在图像范围内
        if 0 <= pixel_x < image_width and 0 <= pixel_y < image_height:
            joints_2d[i, 0] = pixel_x
            joints_2d[i, 1] = pixel_y
        # 否则保持 [-1, -1]（超出视野）
    
    return joints_2d


def compute_2d_joints_3rd_view(joints_smplx, init_position, init_yaw, camera_hfov, 
                                image_width=1280, image_height=720):
    """
    完整流程：从SMPLX 3D关节计算3rd view的2D关节位置GT
    
    完整变换链（参考 HAND_CROP_REPROJECTION_GUIDE.md）:
    SMPLX Coords (m) → Unreal Coords (m) → Yaw旋转 → 世界坐标 (m) 
    → 相机坐标 (m) → 2D图像坐标 (pixels)
    
    Args:
        joints_smplx: (55, 3) numpy array, SMPLX坐标系中的关节位置（包含transl）
        init_position: (3,) numpy array, CSV中的初始化位置 [X, Y, Z]（米）
        init_yaw: float, CSV中的Yaw角度（度数）
        camera_hfov: float, 相机水平视场角（度数）
        image_width: int, 图像宽度（像素，默认1280）
        image_height: int, 图像高度（像素，默认720）
    
    Returns:
        joints_2d: (55, 2) numpy array, 2D像素坐标 [u, v]
                   如果关节不可见（在相机后面或超出视野），对应位置为 [-1, -1]
    """
    # 步骤1-3: 计算世界坐标
    joints_world = compute_3rd_view_world_coords(joints_smplx, init_position, init_yaw)
    
    # 步骤4: 世界坐标 → 相机坐标
    camera_pos_3rd = np.array([0.0, 0.0, 1.00])  # 相机固定位置（米），修正为1.0m
    joints_camera = world_to_camera_coords_3rd(joints_world, camera_pos_3rd)
    
    # 步骤5: 相机坐标 → 2D图像坐标
    joints_2d = project_camera_to_image_3rd(joints_camera, camera_hfov, image_width, image_height)
    
    return joints_2d


# ============================================================================
# 6D连续旋转表示转换工具
# ============================================================================

def axis_angle_to_rotation_matrix(axis_angle):
    """
    将轴角表示转换为旋转矩阵
    
    Args:
        axis_angle: (3,) numpy array，轴角表示
    
    Returns:
        rotation_matrix: (3, 3) numpy array，旋转矩阵
    """
    from scipy.spatial.transform import Rotation as R
    return R.from_rotvec(axis_angle).as_matrix()


def rotation_matrix_to_6d(rotation_matrix):
    """
    将旋转矩阵转换为6D连续表示
    
    6D连续表示使用旋转矩阵的前两列（共6个参数），这样可以避免轴角表示的不连续性问题。
    在使用时，可以通过Gram-Schmidt正交化从这6个参数恢复完整的旋转矩阵。
    
    Args:
        rotation_matrix: (3, 3) numpy array，旋转矩阵
    
    Returns:
        rot_6d: (6,) numpy array，6D连续表示 [col1_x, col1_y, col1_z, col2_x, col2_y, col2_z]
    """
    # 取旋转矩阵的前两列
    col1 = rotation_matrix[:, 0]  # (3,)
    col2 = rotation_matrix[:, 1]  # (3,)
    rot_6d = np.concatenate([col1, col2], axis=0)  # (6,)
    return rot_6d


def axis_angle_to_6d(axis_angle):
    """
    将轴角表示转换为6D连续表示
    
    Args:
        axis_angle: (3,) numpy array，轴角表示
    
    Returns:
        rot_6d: (6,) numpy array，6D连续表示
    """
    rotation_matrix = axis_angle_to_rotation_matrix(axis_angle)
    return rotation_matrix_to_6d(rotation_matrix)


def convert_body_pose_to_6d(body_pose_axis_angle):
    """
    将body_pose从轴角表示转换为6D连续表示
    
    Args:
        body_pose_axis_angle: (63,) numpy array，21个关节的轴角表示（每个关节3维）
    
    Returns:
        body_pose_6d: (126,) numpy array，21个关节的6D连续表示（每个关节6维）
    """
    body_pose_6d_list = []
    
    # 21个关节，每个关节3维轴角
    for i in range(21):
        axis_angle = body_pose_axis_angle[i*3:(i+1)*3]  # (3,)
        rot_6d = axis_angle_to_6d(axis_angle)  # (6,)
        body_pose_6d_list.append(rot_6d)
    
    body_pose_6d = np.concatenate(body_pose_6d_list, axis=0)  # (126,)
    return body_pose_6d


# ============================================================================
# MMDetection检测器
# ============================================================================

def init_mmdet_detector(det_config=None, det_checkpoint=None, device='cuda'):
    """
    初始化MMDetection检测器
    
    Args:
        det_config: 检测器配置文件路径
        det_checkpoint: 检测器权重文件路径
        device: 'cuda' or 'cpu'
    
    Returns:
        model: MMDet检测器模型
        config: 修改后的完整 config 对象（用于 inference）
    """
    try:
        from mmdet.apis import init_detector
        import mmcv  # 用于加载和修改 config
    except ImportError:
        print("❌ Error: mmdet not installed. Install with: pip install mmdet")
        sys.exit(1)
    
    # 默认使用Faster R-CNN
    if det_config is None:
        # 使用mmdet包内的配置文件
        import mmdet
        mmdet_config_dir = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs')
        det_config = os.path.join(mmdet_config_dir, 'faster_rcnn', 'faster-rcnn_r50_fpn_1x_coco.py')
    
    if det_checkpoint is None:
        det_checkpoint = os.path.join(
            project_root,
            'pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'
        )
    
    # 检查文件是否存在
    if not os.path.exists(det_checkpoint):
        print(f"❌ Error: Detector checkpoint not found: {det_checkpoint}")
        print("Please download Faster R-CNN weights from MMDetection model zoo")
        sys.exit(1)
    
    # 🔧 加载 config 并应用兼容性 patch（针对 mmdet 2.x）
    config = mmcv.Config.fromfile(det_config)
    
    # Patch 1: 解决 test_cfg 重复冲突（如果存在顶层 test_cfg）
    if config.get('test_cfg') is not None and config.model.get('test_cfg') is not None:
        config.model.test_cfg = config.test_cfg  # 合并到 model
        config.test_cfg = None  # 删除顶层
        print("✅ test_cfg conflict fixed for mmdet 2.x!")
    
    # Patch 2: 删除 model 中的 data_preprocessor（mmdet 2.x 不支持，3.x 引入）
    if hasattr(config.model, 'data_preprocessor'):
        del config.model.data_preprocessor
        print("✅ data_preprocessor removed for mmdet 2.x compatibility!")
    
    # Patch 3: 确保 data.test.pipeline 存在（mmdet 2.x inference 需要）
    if config.get('data') is None:
        config.data = mmcv.ConfigDict()
    if config.data.get('test') is None:
        config.data.test = mmcv.ConfigDict()
    if not config.data.test.get('pipeline'):
        # 添加标准 test pipeline（LoadImageFromFile + 基本 transform）
        # 注意：必须使用 ConfigDict 而不是普通 dict，因为 mmdet 2.x inference_detector 需要属性访问
        config.data.test.pipeline = [
            mmcv.ConfigDict(type='LoadImageFromFile'),  # 加载图像
            mmcv.ConfigDict(type='MultiScaleFlipAug',
                 img_scale=(1333, 800),  # 默认 scale
                 flip=False,
                 transforms=[
                     mmcv.ConfigDict(type='Resize', keep_ratio=True),
                     mmcv.ConfigDict(type='RandomFlip'),
                     mmcv.ConfigDict(type='Normalize', mean=[123.675, 116.28, 103.53], 
                          std=[58.395, 57.12, 57.375], to_rgb=True),
                     mmcv.ConfigDict(type='Pad', size_divisor=32),
                     mmcv.ConfigDict(type='ImageToTensor', keys=['img']),
                     mmcv.ConfigDict(type='Collect', keys=['img']),
                 ])
        ]
        print("✅ Standard test pipeline added for mmdet 2.x inference!")
    
    # 🔧 传入修改后的 config 对象（而非路径）
    print(f"   Loading detector: {os.path.basename(det_checkpoint)}")
    model = init_detector(config, det_checkpoint, device=device)
    
    # 返回 model 和 config（用于后续 inference_detector）
    return model, config


def detect_person_bbox_batch(detector, img_paths, conf_thr=0.5, device='cuda', detector_config=None):
    """
    批量检测图片中的人物bbox（GPU加速）
    
    Args:
        detector: MMDet检测器
        img_paths: 图片路径列表
        conf_thr: 置信度阈值
        device: 'cuda' or 'cpu'
        detector_config: mmdet config 对象（用于处理 mmdet 2.x inference）
    
    Returns:
        bboxes: list of bbox [x1, y1, x2, y2, score] 或 None
    """
    try:
        from mmdet.apis import inference_detector
    except ImportError:
        return [None] * len(img_paths)
    
    # 批量读取图像（多线程加速）
    from concurrent.futures import ThreadPoolExecutor
    
    def load_image(idx_path):
        idx, img_path = idx_path
        if not os.path.exists(img_path):
            return idx, None
        img = cv2.imread(img_path)
        return idx, img
    
    imgs = []
    valid_indices = []
    
    # 使用24个线程并行加载图像
    with ThreadPoolExecutor(max_workers=32) as executor:
        results = list(executor.map(load_image, enumerate(img_paths)))
    
    for idx, img in results:
        if img is not None:
            imgs.append(img)
            valid_indices.append(idx)
    
    if len(imgs) == 0:
        return [None] * len(img_paths)
    
    # 批量检测（mmdet 2.x 需要 config 对象）
    if detector_config is not None:
        results = inference_detector(detector, imgs)
    else:
        results = inference_detector(detector, imgs)
    
    # 处理结果
    bboxes = [None] * len(img_paths)
    
    for i, result in enumerate(results):
        original_idx = valid_indices[i]
        
        # 处理结果（MMDet 3.x返回DetDataSample对象）
        if hasattr(result, 'pred_instances'):
            # MMDet 3.x格式
            pred_instances = result.pred_instances
            
            # 获取person类别（COCO中person是类别0）
            labels = pred_instances.labels.cpu().numpy()
            scores = pred_instances.scores.cpu().numpy()
            bboxes_raw = pred_instances.bboxes.cpu().numpy()  # [x1, y1, x2, y2]
            
            # 过滤person类别
            person_mask = labels == 0
            if not person_mask.any():
                continue
            
            person_bboxes = bboxes_raw[person_mask]
            person_scores = scores[person_mask]
            
            # 过滤置信度低的检测
            conf_mask = person_scores >= conf_thr
            if not conf_mask.any():
                continue
            
            person_bboxes = person_bboxes[conf_mask]
            person_scores = person_scores[conf_mask]
            
            # 选择置信度最高的bbox
            best_idx = np.argmax(person_scores)
            bbox = np.concatenate([person_bboxes[best_idx], [person_scores[best_idx]]])
            
            bboxes[original_idx] = bbox
        else:
            # 兼容 MMDet 2.x 格式（numpy arrays）
            bbox_result = result
            
            # MMDet 2.x 有两种可能的返回格式：
            # 格式1: (bbox_result_per_class, segm_result_per_class) - tuple of length 2
            # 格式2: bbox_result_per_class - list of length 80 (COCO classes)
            
            if isinstance(bbox_result, tuple) and len(bbox_result) == 2:
                # 格式1: (bbox_result, segm_result)
                bbox_result = bbox_result[0]
            
            # 现在bbox_result应该是list of length 80
            # 提取person类别的bbox（COCO中类别0是person）
            if isinstance(bbox_result, (list, tuple)) and len(bbox_result) > 0:
                person_bboxes = bbox_result[0]  # 类别0是person
                
                if len(person_bboxes) == 0:
                    continue
                
                # 过滤置信度低的检测
                valid_bboxes = person_bboxes[person_bboxes[:, 4] >= conf_thr]
                
                if len(valid_bboxes) == 0:
                    continue
                
                # 选择置信度最高的bbox
                best_idx = np.argmax(valid_bboxes[:, 4])
                bbox = valid_bboxes[best_idx]  # [x1, y1, x2, y2, score]
                
                bboxes[original_idx] = bbox
    
    return bboxes


def detect_person_bbox(detector, img_path, conf_thr=0.5, device='cuda'):
    """
    检测图片中的人物bbox
    
    Args:
        detector: MMDet检测器
        img_path: 图片路径
        conf_thr: 置信度阈值
        device: 'cuda' or 'cpu'
    
    Returns:
        bbox: [x1, y1, x2, y2, score] (XYXY格式) 或 None
    """
    try:
        from mmdet.apis import inference_detector
    except ImportError:
        print("❌ Error: mmdet not installed")
        return None
    
    # 读取图像
    if not os.path.exists(img_path):
        return None
    
    img = cv2.imread(img_path)
    if img is None:
        return None
    
    # 检测
    result = inference_detector(detector, img)
    
    # 处理结果（MMDet 3.x返回DetDataSample对象）
    if hasattr(result, 'pred_instances'):
        # MMDet 3.x格式
        pred_instances = result.pred_instances
        
        # 获取person类别（COCO中person是类别0）
        labels = pred_instances.labels.cpu().numpy()
        scores = pred_instances.scores.cpu().numpy()
        bboxes = pred_instances.bboxes.cpu().numpy()  # [x1, y1, x2, y2]
        
        # 过滤person类别
        person_mask = labels == 0
        if not person_mask.any():
            return None
        
        person_bboxes = bboxes[person_mask]
        person_scores = scores[person_mask]
        
        # 过滤置信度低的检测
        conf_mask = person_scores >= conf_thr
        if not conf_mask.any():
            return None
        
        person_bboxes = person_bboxes[conf_mask]
        person_scores = person_scores[conf_mask]
        
        # 选择置信度最高的bbox
        best_idx = np.argmax(person_scores)
        bbox = np.concatenate([person_bboxes[best_idx], [person_scores[best_idx]]])
        
        return bbox  # [x1, y1, x2, y2, score]
    else:
        # 旧版本MMDet格式（兼容）
        if isinstance(result, tuple):
            bbox_result, segm_result = result
        else:
            bbox_result = result
        
        # 提取person类别的bbox
        person_bboxes = bbox_result[0]  # 类别0是person
        
        if len(person_bboxes) == 0:
            return None
        
        # 过滤置信度低的检测
        valid_bboxes = person_bboxes[person_bboxes[:, 4] >= conf_thr]
        
        if len(valid_bboxes) == 0:
            return None
        
        # 选择置信度最高的bbox
        best_idx = np.argmax(valid_bboxes[:, 4])
        bbox = valid_bboxes[best_idx]
        
        return bbox  # [x1, y1, x2, y2, score]


def xyxy_to_xywh(bbox_xyxy):
    """
    转换bbox格式: XYXY -> XYWH
    
    Args:
        bbox_xyxy: [x1, y1, x2, y2] 或 [x1, y1, x2, y2, score]
    
    Returns:
        bbox_xywh: [x, y, w, h]
    """
    x1, y1, x2, y2 = bbox_xyxy[0], bbox_xyxy[1], bbox_xyxy[2], bbox_xyxy[3]
    
    x = x1
    y = y1
    w = x2 - x1
    h = y2 - y1
    
    return np.array([x, y, w, h], dtype=np.float32)


# ============================================================================
# SMPLX模型加载和前向传播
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
        flat_hand_mean=True,
        use_hands=True,
        use_face=True,
    ).to(device)
    
    return model


def smplx_forward(smplx_model, smplx_params, device='cuda'):
    """
    SMPLX前向传播，获取3D关节位置
    
    ⭐⭐⭐ 重要更新：使用真实的 global_orient（包含Yaw旋转） ⭐⭐⭐
    
    修改历史：
    - 之前版本：强制 global_orient=0 以对齐训练时的FK（仅用于局部坐标）
    - 当前版本：使用完整的 global_orient，通过旋转矩阵正确叠加：
      1. 从NPZ获取原始global_orient（轴角表示）
      2. 从CSV获取Yaw旋转角度（Y轴旋转）
      3. 将两者都转换为旋转矩阵
      4. 进行矩阵乘法：R_combined = R_yaw * R_original
      5. 转换回轴角表示
    
    这样GT和预测的3D joints都在全局坐标系中，包含真实的全局旋转。
    
    ⚠️ 重要：global_orient是轴角表示（axis-angle），不能直接修改单个维度！
    必须通过旋转矩阵进行正确的旋转叠加。
    
    Args:
        smplx_model: SMPLX模型
        smplx_params: dict包含 body_pose, betas, global_orient, transl, hand_pose等
                     注意：global_orient应已经通过旋转矩阵正确叠加了Yaw旋转
        device: 'cuda' or 'cpu'
    
    Returns:
        joints_3d: (127, 3) numpy array, SMPLX 3D关节位置（全局坐标系）
        vertices: (10475, 3) numpy array, SMPLX 3D顶点位置（全局坐标系）
    """
    # 转换为tensor并移到设备
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(device)
        return x
    
    # ⭐ 使用真实的 global_orient（包含Yaw旋转）
    global_orient = to_tensor(smplx_params['global_orient']).reshape(1, -1)
    
    # SMPLX前向
    output = smplx_model(
        body_pose=to_tensor(smplx_params['body_pose']).reshape(1, -1),
        betas=to_tensor(smplx_params['betas']).unsqueeze(0),
        global_orient=global_orient,  # ⭐ 使用真实值，不再强制为0
        transl=to_tensor(smplx_params['transl']).unsqueeze(0),
        jaw_pose=to_tensor(smplx_params.get('jaw_pose', np.zeros(3))).reshape(1, -1),
        leye_pose=to_tensor(smplx_params.get('left_eye_pose', np.zeros(3))).reshape(1, -1),
        reye_pose=to_tensor(smplx_params.get('right_eye_pose', np.zeros(3))).reshape(1, -1),
        left_hand_pose=to_tensor(smplx_params.get('left_hand_pose', np.zeros(45))).reshape(1, -1),
        right_hand_pose=to_tensor(smplx_params.get('right_hand_pose', np.zeros(45))).reshape(1, -1),
        return_verts=True,
        return_full_pose=False,
    )
    
    joints_3d = output.joints[0].detach().cpu().numpy()
    vertices = output.vertices[0].detach().cpu().numpy()
    
    return joints_3d, vertices


def extract_mo2cap2_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Mo2Cap2的15个身体关节
    
    Mo2Cap2关节定义（基于mmpose/data/keypoints_mapping/mo2cap2.py）:
    0: neck, 1: right_shoulder, 2: right_elbow, 3: right_wrist,
    4: left_shoulder, 5: left_elbow, 6: left_wrist,
    7: right_hip, 8: right_knee, 9: right_ankle, 10: right_foot,
    11: left_hip, 12: left_knee, 13: left_ankle, 14: left_foot
    
    SMPLX关节定义（基于mmpose/data/keypoints_mapping/smplx.py）:
    0: pelvis, 1: left_hip, 2: right_hip, 3: spine1, 4: left_knee,
    5: right_knee, 6: spine2, 7: left_ankle, 8: right_ankle, 9: spine3,
    10: left_foot, 11: right_foot, 12: neck, 13: left_collar, 14: right_collar,
    15: head, 16: left_shoulder, 17: right_shoulder, 18: left_elbow,
    19: right_elbow, 20: left_wrist, 21: right_wrist, ...
    """
    # SMPLX到Mo2Cap2的正确映射（基于关节名称匹配）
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
    
    mo2cap2_joints = smplx_joints[mo2cap2_from_smplx_mapping]  # (15, 3)
    
    # 转换为local坐标：减去pelvis (index 0)，使根关节在原点
    pelvis_pos = smplx_joints[0]  # (3,)
    mo2cap2_joints = mo2cap2_joints - pelvis_pos  # 广播减法
    
    return mo2cap2_joints


def extract_wholebody_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Wholebody 55个关节（严格对齐mmpose/data/keypoints_mapping/smplx.py前55个）
    
    包含：
    - 0-24: 身体25个关节 (pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes)
    - 25-39: 左手15个关节 (left_index/middle/pinky/ring/thumb各3个，共15个)
    - 40-54: 右手15个关节 (right_index/middle/pinky/ring/thumb各3个，共15个)
    
    总计：55个关节
    
    ⚠️ 已弃用：建议使用 extract_body_joints, extract_left_hand_local_joints, extract_right_hand_local_joints
    """
    # 直接取前55个关节，SMPLX FK输出中这55个是完整的wholebody表示
    # 0-24: 身体 (25个)
    # 25-39: 左手 (15个)
    # 40-54: 右手 (15个)
    wholebody_indices = list(range(55))
    
    wholebody_joints = smplx_joints[wholebody_indices]  # (55, 3)
    
    # 转换为local坐标：减去pelvis (index 0)，使根关节在原点
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos  # 广播减法
    
    return wholebody_joints


def extract_body_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取身体29个关节（索引 0-24 + 手部关键点）
    
    ⭐ 重要：先对所有55个关节做pelvis局部化，再提取body部分，确保数据一致性 ⭐
    
    包含：
    - pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes
    - 新增：Left Index1 (25), Left Pinky1 (31), Right Index1 (40), Right Pinky1 (46)
    
    Returns:
        smplx_body_joints: (29, 3) numpy array，以pelvis为原点的局部坐标系
    """
    # 提取前55个关节（wholebody）
    wholebody_joints = smplx_joints[:55].copy()  # (55, 3) 显式拷贝，避免修改原数组
    
    # 转换为pelvis局部坐标系（对所有55个关节）
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos  # 广播减法
    
    # 提取身体部分（前25个关节）
    body_basic = wholebody_joints[:25]  # (25, 3)
    
    # 提取新增的手部关键点
    # 25: Left Index1, 31: Left Pinky1, 40: Right Index1, 46: Right Pinky1
    hand_keypoints_indices = [25, 31, 40, 46]
    hand_keypoints = wholebody_joints[hand_keypoints_indices]  # (4, 3)
    
    # 合并
    smplx_body_joints = np.concatenate([body_basic, hand_keypoints], axis=0)  # (29, 3)
    
    return smplx_body_joints


def extract_left_hand_local_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取左手16个关节（索引 25-39 + Left Elbow）
    
    ⭐ 重要：返回的是以left_wrist为原点的局部坐标系 ⭐
    ⭐ 先对所有55个关节做pelvis局部化，再对手部做wrist局部化 ⭐
    
    包含：
    - left_index/middle/pinky/ring/thumb各3个关节（MCP, PIP, DIP），共15个
    - 新增：Left Elbow (18)
    
    Returns:
        left_hand_local_joints: (16, 3) numpy array，以left_wrist (index 20)为原点的局部坐标系
    """
    # 提取前55个关节（wholebody）
    wholebody_joints = smplx_joints[:55].copy()  # (55, 3) 显式拷贝
    
    # 第一步：转换为pelvis局部坐标系
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos
    
    # 第二步：提取左手关节（索引 25-39）
    left_hand_joints = wholebody_joints[25:40]  # (15, 3)
    
    # 新增：Left Elbow (18)
    left_elbow = wholebody_joints[18:19]  # (1, 3)
    
    # 合并
    left_hand_joints_extended = np.concatenate([left_hand_joints, left_elbow], axis=0)  # (16, 3)
    
    # 第三步：转换为left_wrist局部坐标系
    left_wrist_local = wholebody_joints[20]  # left_wrist在pelvis局部坐标系中的位置
    left_hand_local_joints = left_hand_joints_extended - left_wrist_local
    
    return left_hand_local_joints


def extract_right_hand_local_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取右手16个关节（索引 40-54 + Right Elbow）
    
    ⭐ 重要：返回的是以right_wrist为原点的局部坐标系 ⭐
    ⭐ 先对所有55个关节做pelvis局部化，再对手部做wrist局部化 ⭐
    
    包含：
    - right_index/middle/pinky/ring/thumb各3个关节（MCP, PIP, DIP），共15个
    - 新增：Right Elbow (19)
    
    Returns:
        right_hand_local_joints: (16, 3) numpy array，以right_wrist (index 21)为原点的局部坐标系
    """
    # 提取前55个关节（wholebody）
    wholebody_joints = smplx_joints[:55].copy()  # (55, 3) 显式拷贝
    
    # 第一步：转换为pelvis局部坐标系
    pelvis_pos = smplx_joints[0]  # (3,)
    wholebody_joints = wholebody_joints - pelvis_pos
    
    # 第二步：提取右手关节（索引 40-54）
    right_hand_joints = wholebody_joints[40:55]  # (15, 3)
    
    # 新增：Right Elbow (19)
    right_elbow = wholebody_joints[19:20]  # (1, 3)
    
    # 合并
    right_hand_joints_extended = np.concatenate([right_hand_joints, right_elbow], axis=0)  # (16, 3)
    
    # 第三步：转换为right_wrist局部坐标系
    right_wrist_local = wholebody_joints[21]  # right_wrist在pelvis局部坐标系中的位置
    right_hand_local_joints = right_hand_joints_extended - right_wrist_local
    
    return right_hand_local_joints


# ============================================================================
# 图片扫描和配对
# ============================================================================

def parse_filename(filename):
    """
    解析文件名，提取序列号和帧号
    
    格式: seq_XXXXXX_frame_YYYY_ego.png/.jpg 或 seq_XXXXXX_frame_YYYY_3rd.png/.jpg
    
    Returns:
        (seq_num, frame_num) or None
    """
    try:
        # 移除扩展名（支持.png和.jpg）
        base_name = filename.replace('.png', '').replace('.jpg', '')
        parts = base_name.split('_')
        if len(parts) >= 4 and parts[0] == 'seq' and parts[2] == 'frame':
            seq_num = parts[1]
            frame_num = parts[3]
            return (seq_num, frame_num)
    except:
        pass
    return None


def scan_image_pairs(pov_img_dir, third_img_dir, symlink_root=None):
    """
    扫描POV和3rd图片文件夹，找到配对的图片
    
    Args:
        pov_img_dir: POV图片目录
        third_img_dir: 3rd图片目录
        symlink_root: 如果不为None，则在此目录下创建images_ego和images_3rd_crop子目录，并创建软链
                      ⭐ 注意：Crop版本使用images_3rd_crop而不是images_3rd，避免与非crop版本冲突
                      文件名将加上前缀（源目录的倒数第二层目录名）
    
    Returns:
        paired_images: list of dict
            [
                {
                    'pov_path': 'prefix_seq_000000_frame_0002_ego.png', # 新文件名（用于PKL）
                    '3rd_path': 'prefix_seq_000000_frame_0002_3rd.png', # 新文件名（用于PKL）
                    'pov_rel_path': 'seq_000000_frame_0002_ego.png',    # 原始文件名（用于读取）
                    '3rd_rel_path': 'seq_000000_frame_0002_3rd.png',    # 原始文件名（用于读取）
                    'seq_num': '000000',
                    'frame_num': '0002'
                },
                ...
            ]
    """
    print("\n" + "=" * 80)
    print("🔍 扫描图片文件夹")
    print("=" * 80)
    
    # 确定前缀
    # 例如: /home/boyang_intern/images/highbmi_5000/highbmi_image_ego
    # parent: /home/boyang_intern/images/highbmi_5000
    # name: highbmi_5000
    prefix = ""
    if symlink_root:
        parent_dir = os.path.basename(os.path.dirname(os.path.normpath(pov_img_dir)))
        prefix = f"{parent_dir}_"
        print(f"💡 Filename prefix: {prefix}")
        
        # 创建目标目录 (⭐ Crop版本使用images_3rd_crop)
        target_ego_dir = os.path.join(symlink_root, 'images_ego')
        target_3rd_dir = os.path.join(symlink_root, 'images_3rd_crop')  # ⭐ 修改为images_3rd_crop
        os.makedirs(target_ego_dir, exist_ok=True)
        os.makedirs(target_3rd_dir, exist_ok=True)
        print(f"📂 Symlink targets: \n   {target_ego_dir}\n   {target_3rd_dir}")
    
    # 扫描POV图片 (支持png和jpg格式)
    pov_images = sorted(glob.glob(os.path.join(pov_img_dir, '*.png')) + 
                        glob.glob(os.path.join(pov_img_dir, '*.jpg')))
    print(f"📊 Found {len(pov_images)} POV images")
    
    # 扫描3rd图片 (支持png和jpg格式)
    third_images = sorted(glob.glob(os.path.join(third_img_dir, '*.png')) + 
                          glob.glob(os.path.join(third_img_dir, '*.jpg')))
    print(f"📊 Found {len(third_images)} 3rd-person images")
    
    # 解析POV图片
    pov_dict = {}  # (seq, frame) -> filename
    for img_path in pov_images:
        filename = os.path.basename(img_path)
        parsed = parse_filename(filename)
        if parsed:
            pov_dict[parsed] = filename
    
    # 解析3rd图片
    third_dict = {}  # (seq, frame) -> filename
    for img_path in third_images:
        filename = os.path.basename(img_path)
        parsed = parse_filename(filename)
        if parsed:
            third_dict[parsed] = filename
    
    # 找到配对的图片
    paired_images = []
    pov_keys = set(pov_dict.keys())
    third_keys = set(third_dict.keys())
    common_keys = pov_keys & third_keys
    
    print(f"\n📋 Image pairing statistics:")
    print(f"   POV images parsed: {len(pov_keys)}")
    print(f"   3rd images parsed: {len(third_keys)}")
    print(f"   ✅ Matched pairs: {len(common_keys)}")
    print(f"   ⚠️  POV-only: {len(pov_keys - third_keys)}")
    print(f"   ⚠️  3rd-only: {len(third_keys - pov_keys)}")
    
    if len(common_keys) == 0:
        print("❌ Error: No matched pairs found!")
        sys.exit(1)
    
    # 构建配对列表并创建软链
    for (seq_num, frame_num) in tqdm(sorted(common_keys), desc="Creating symlinks" if symlink_root else "Pairing images"):
        pov_filename = pov_dict[(seq_num, frame_num)]
        third_filename = third_dict[(seq_num, frame_num)]
        
        new_pov_filename = f"{prefix}{pov_filename}"
        new_third_filename = f"{prefix}{third_filename}"
        
        if symlink_root:
            # Create symlinks
            # POV
            src_pov = os.path.join(pov_img_dir, pov_filename)
            dst_pov = os.path.join(target_ego_dir, new_pov_filename)
            if not os.path.exists(dst_pov):
                os.symlink(src_pov, dst_pov)
                
            # 3rd
            src_third = os.path.join(third_img_dir, third_filename)
            dst_third = os.path.join(target_3rd_dir, new_third_filename)
            if not os.path.exists(dst_third):
                os.symlink(src_third, dst_third)
        
        paired_images.append({
            'pov_path': new_pov_filename,      # New name for PKL
            '3rd_path': new_third_filename,    # New name for PKL
            'pov_rel_path': pov_filename,      # Original name for reading
            '3rd_rel_path': third_filename,    # Original name for reading
            'seq_num': seq_num,
            'frame_num': frame_num,
        })
    
    print(f"\n✅ Total matched pairs: {len(paired_images)}")
    print(f"   Sample pair: {paired_images[0]['pov_path']} <-> {paired_images[0]['3rd_path']}")
    
    return paired_images


# ============================================================================
# SMPLX标注加载
# ============================================================================

def load_smplx_annotations(smplx_dir, paired_images):
    """
    加载SMPLX标注文件
    
    Returns:
        seq_data_dict: dict
            {
                'seq_num': {
                    'betas': (10,),
                    'poses': (N_frames, 165),
                    'global_ori': (N_frames, 3),
                    'trans': (N_frames, 3),
                    'gender': 'male' or 'female',
                },
                ...
            }
    """
    print("\n" + "=" * 80)
    print("📦 加载SMPLX标注文件")
    print("=" * 80)
    
    # 找到所有需要的序列
    seq_nums = sorted(set([pair['seq_num'] for pair in paired_images]))
    print(f"📊 Found {len(seq_nums)} unique sequences")
    
    seq_data_dict = {}
    
    for seq_num in tqdm(seq_nums, desc="Loading NPZ files"):
        npz_path = os.path.join(smplx_dir, f"seq_{seq_num}.npz")
        
        if not os.path.exists(npz_path):
            print(f"⚠️  Warning: NPZ file not found: {npz_path}")
            continue
        
        try:
            data = np.load(npz_path, allow_pickle=True)
            
            # 提取数据
            seq_data = {
                'betas': data['betas'],
                'poses': data['poses'],
                'global_ori': data['global_ori'],
                'trans': data['trans'],
                'gender': str(data['gender']),
            }
            
            # 确保数据格式正确
            if isinstance(seq_data['betas'], list):
                seq_data['betas'] = np.array(seq_data['betas'], dtype=np.float32)
            if isinstance(seq_data['poses'], list):
                seq_data['poses'] = np.array(seq_data['poses'], dtype=np.float32)
            if isinstance(seq_data['global_ori'], list):
                seq_data['global_ori'] = np.array(seq_data['global_ori'], dtype=np.float32)
            if isinstance(seq_data['trans'], list):
                seq_data['trans'] = np.array(seq_data['trans'], dtype=np.float32)
            
            seq_data_dict[seq_num] = seq_data
            
        except Exception as e:
            print(f"❌ Error loading {npz_path}: {e}")
            continue
    
    print(f"✅ Successfully loaded {len(seq_data_dict)} sequences")
    
    return seq_data_dict


# ============================================================================
# CSV解析：获取每个sequence的渲染参数（Yaw、初始化位置、相机HFOV）
# ============================================================================

def parse_csv_render_params(csv_path):
    """
    从CSV文件中解析每个sequence的渲染参数
    
    CSV格式（每两行一组）：
    1,Group,None,0.0,0.0,100.0,0.0,0.0,0.0,sequence_name=seq_000000;frames=264;camera_hfov=65.470451
    2,Body,male_37_nl_6248_0016,370.06,99.78,0.0,40.08,0.0,0.0,start_frame=1;texture_body=...
    
    提取信息：
    - Group行的Comment列: sequence_name, camera_hfov
    - Body行的X, Y, Z, Yaw列: 初始化位置和旋转
    
    Args:
        csv_path: CSV文件路径
    
    Returns:
        dict: {sequence_name: {
                  'yaw': float (度数),
                  'init_position': np.array([x, y, z]) (Unreal坐标系，单位：厘米),
                  'camera_hfov': float (度数)
              }}
    """
    import csv
    import re
    
    if not os.path.exists(csv_path):
        print(f"⚠️  Warning: CSV file not found: {csv_path}")
        return {}
    
    print(f"\n📄 解析CSV文件: {csv_path}")
    
    render_params = {}
    current_sequence = None
    current_hfov = None
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                row_type = row.get('Type', '')
                
                if row_type == 'Group':
                    # 解析sequence_name和camera_hfov
                    comment = row.get('Comment', '')
                    
                    # 提取sequence_name
                    match_seq = re.search(r'sequence_name=([^;]+)', comment)
                    if match_seq:
                        current_sequence = match_seq.group(1)
                    
                    # 提取camera_hfov
                    match_hfov = re.search(r'camera_hfov=([\d.]+)', comment)
                    if match_hfov:
                        current_hfov = float(match_hfov.group(1))
                
                elif row_type == 'Body' and current_sequence is not None:
                    # 读取初始化位置和Yaw角度
                    try:
                        init_x = float(row.get('X', '0.0'))  # 厘米
                        init_y = float(row.get('Y', '0.0'))  # 厘米
                        init_z = float(row.get('Z', '0.0'))  # 厘米
                        yaw_degrees = float(row.get('Yaw', '0.0'))  # 度数
                        
                        # 转换为米（SMPLX使用米作为单位）
                        init_position = np.array([init_x / 100.0, init_y / 100.0, init_z / 100.0])
                        
                        render_params[current_sequence] = {
                            'yaw': yaw_degrees,
                            'init_position': init_position,
                            'camera_hfov': current_hfov if current_hfov is not None else 65.470451  # 默认值
                        }
                    except ValueError as e:
                        print(f"⚠️  Warning: Invalid values for {current_sequence}: {e}")
                        render_params[current_sequence] = {
                            'yaw': 0.0,
                            'init_position': np.array([0.0, 0.0, 0.0]),
                            'camera_hfov': 65.470451
                        }
                    
                    current_sequence = None  # 重置
                    current_hfov = None
        
        print(f"✅ 成功解析 {len(render_params)} 个sequence的渲染参数")
        
        # 显示前3个示例
        print("\n📊 渲染参数示例（前3个）:")
        for i, (seq, params) in enumerate(list(render_params.items())[:3]):
            print(f"   {seq}:")
            print(f"      Yaw: {params['yaw']:.2f}°")
            print(f"      Init Position: {params['init_position']} (m)")
            print(f"      Camera HFOV: {params['camera_hfov']:.2f}°")
        if len(render_params) > 3:
            print(f"   ... 还有 {len(render_params) - 3} 个")
        
        return render_params
    
    except Exception as e:
        print(f"❌ 解析CSV失败: {e}")
        import traceback
        traceback.print_exc()
        return {}


def parse_yaw_from_csv(csv_path):
    """
    从CSV文件中解析每个sequence的Yaw旋转角度（向后兼容函数）
    
    ⚠️ 已过时：建议使用 parse_csv_render_params() 获取完整的渲染参数
    
    CSV格式（每两行一组）：
    1,Group,None,0.0,0.0,100.0,0.0,0.0,0.0,sequence_name=seq_000000;frames=264;camera_hfov=65.470451
    2,Body,male_37_nl_6248_0016,370.06,99.78,0.0,40.08,0.0,0.0,start_frame=1;texture_body=...
    
    关注：
    - Group行的Comment列中的sequence_name
    - Body行的Yaw列（单位：度，范围0-360，顺时针为正）
    
    Args:
        csv_path: CSV文件路径
    
    Returns:
        dict: {sequence_name: yaw_degrees}
              例如 {'seq_000000': 40.08, 'seq_000001': 279.09, ...}
    """
    render_params = parse_csv_render_params(csv_path)
    return {seq: params['yaw'] for seq, params in render_params.items()}


def convert_yaw_to_global_orient_y(yaw_degrees):
    """
    将CSV中的Yaw角度转换为SMPLX global_orient的第二维（Y轴旋转）
    
    转换规则：
    1. CSV的Yaw: 度数，0-360，俯视顺时针为正
    2. SMPLX global_orient[1]: 弧度，逆时针为正
    3. 转换公式: global_orient_y = -yaw_degrees * pi / 180
    4. 归一化到 [-pi, pi]
    
    Args:
        yaw_degrees: Yaw角度（度数，0-360）
    
    Returns:
        float: global_orient的Y轴分量（弧度，[-pi, pi]）
    """
    # 转换为弧度并取负（因为坐标系方向相反）
    yaw_rad = -np.deg2rad(yaw_degrees)
    
    # 归一化到 [-pi, pi]
    yaw_rad = np.arctan2(np.sin(yaw_rad), np.cos(yaw_rad))
    
    return yaw_rad


# ============================================================================
# 读取已有PKL并构建bbox映射
# ============================================================================

def load_existing_bbox_map(pkl_path):
    """
    从已有PKL文件中加载bbox映射
    
    Args:
        pkl_path: 已有PKL文件路径
    
    Returns:
        bbox_map: dict, key='3rd_img_path', value={'bbox_3rd': ..., 'bbox_3rd_raw': ..., 'bbox_quality': ...}
    """
    if not os.path.exists(pkl_path):
        print(f"   ⚠️  Existing PKL not found: {pkl_path}")
        return {}
    
    print(f"\n📂 加载已有PKL文件: {pkl_path}")
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        data_list = data.get('data_list', [])
        print(f"   ✅ 已加载 {len(data_list)} 条已有数据")
        
        # 构建bbox映射表 (以3rd_img_path为key)
        bbox_map = {}
        for item in data_list:
            img_path = item.get('3rd_img_path')
            if img_path and 'bbox_3rd' in item:
                bbox_map[img_path] = {
                    'bbox_3rd': item['bbox_3rd'],
                    'bbox_3rd_raw': item.get('bbox_3rd_raw'),
                    'bbox_quality': item.get('bbox_quality', 0.0),
                }
        
        print(f"   📊 Bbox缓存: {len(bbox_map)} 条")
        return bbox_map
    
    except Exception as e:
        print(f"   ❌ 加载PKL失败: {e}")
        return {}


# ============================================================================
# 主处理流程
# ============================================================================

def compute_hand_bbox_dynamic(wrist_2d, finger_joints_2d, img_w, img_h, expansion_ratio=1.25):
    """
    Calculate hand bbox based on wrist and finger joints.
    
    Args:
        wrist_2d: (2,) [x, y]
        finger_joints_2d: (N, 2) [[x, y], ...]
        img_w, img_h: Image dimensions
        expansion_ratio: Ratio to expand the strict bbox (default 1.25)
        
    Returns:
        bbox: [x, y, w, h] (Loose bbox)
    """
    if wrist_2d[0] < 0 or wrist_2d[1] < 0:
        return None
        
    # Collect all valid points (wrist + fingers)
    valid_points = [wrist_2d]
    for j in finger_joints_2d:
        if j[0] >= 0 and j[1] >= 0:
            valid_points.append(j)
            
    valid_points = np.array(valid_points)
    
    if len(valid_points) <= 1:
        # Fallback: if only wrist is visible or no fingers, use a default small box
        # Center at wrist, size 100x100 (radius 50)
        c_x, c_y = wrist_2d[0], wrist_2d[1]
        L = 100.0
    else:
        # Calculate min/max
        x_min = np.min(valid_points[:, 0])
        x_max = np.max(valid_points[:, 0])
        y_min = np.min(valid_points[:, 1])
        y_max = np.max(valid_points[:, 1])
        
        # Center
        c_x = (x_min + x_max) / 2.0
        c_y = (y_min + y_max) / 2.0
        
        # Dimensions
        w = x_max - x_min
        h = y_max - y_min
        
        # Square side length (strict)
        L = max(w, h)
        # Ensure minimum size
        L = max(L, 20.0)
    
    # Loose side length
    L_loose = L * expansion_ratio
    
    # BBox (centered on computed center)
    bbox = np.array([
        c_x - L_loose / 2.0,
        c_y - L_loose / 2.0,
        L_loose,
        L_loose
    ], dtype=np.float32)
    
    # Sanitize
    return sanitize_bbox(bbox, img_w, img_h)

def process_dual_view_data_with_bbox(
    paired_images, 
    seq_data_dict, 
    smplx_models, 
    detector,
    third_img_dir,
    pov_img_dir,
    device='cuda',
    conf_thr=0.5,
    bbox_ratio=1.25,
    visualize=False,
    vis_output_dir=None,
    checkpoint_path=None,
    save_interval=1000,
    batch_size=8,
    detector_config=None,
    existing_bbox_map=None,
    yaw_map=None,
    render_params=None,
    use_cropped_3rd=False, # ⭐ 新增：是否使用预裁剪的3rd view图像
    bbox_pkl_dir=None,     # ⭐ 新增：预载bbox的pkl目录（仅当use_cropped_3rd=True时使用）
    hand_bbox_ratio=1.5,   # ⭐ 新增：手部BBox的宽放比例
):
    """
    处理双视角数据，生成训练用的PKL格式（包含bbox和2D关节GT）
    
    ⭐⭐ 新增功能：计算3rd view的2D关节位置GT ⭐⭐
    - 基于 HAND_CROP_REPROJECTION_GUIDE.md 的投影流程
    - 从SMPLX 3D关节 → Unreal世界坐标 → 相机坐标 → 2D图像坐标
    - 使用CSV中的初始化位置、Yaw旋转、相机HFOV参数
    
    ⭐ 支持增量处理：
    - 如果提供 existing_bbox_map，则对已存在的图片复用bbox，只检测新图片的bbox
    - 所有关节位置（joint pos GT）都会重新计算，确保一致性
    
    ⭐ 支持使用了预裁剪的3rd view图像 (use_cropped_3rd=True)：
    - 不再使用检测器，而是从 pkl 文件加载 global bbox
    - 2D 关节投影使用 2560x1440 分辨率，并减去 bbox 坐标转换为 local 坐标
    
    Args:
        paired_images: 配对的图片列表
        seq_data_dict: 序列SMPLX数据
        smplx_models: SMPLX模型字典 {'male': model, 'female': model}
        detector: MMDet检测器
        third_img_dir: 3rd view图片目录
        pov_img_dir: POV图片目录
        device: 'cuda' or 'cpu'
        conf_thr: 检测置信度阈值
        bbox_ratio: bbox扩展比例
        visualize: 是否可视化bbox
        vis_output_dir: 可视化输出目录
        checkpoint_path: checkpoint文件路径（用于断点续传）
        save_interval: 自动保存间隔（帧数）
        batch_size: bbox检测批量大小（GPU加速）
        detector_config: mmdet config 对象（用于 mmdet 2.x 兼容性）
        existing_bbox_map: dict, 已有bbox映射 (key='3rd_img_path', value={'bbox_3rd': ..., 'bbox_3rd_raw': ..., 'bbox_quality': ...})
        yaw_map: dict, 每个sequence的Yaw角度 (key='seq_000000', value=yaw_degrees) - 向后兼容，建议使用render_params
        render_params: dict, 每个sequence的完整渲染参数 (key='seq_000000', value={'yaw': ..., 'init_position': ..., 'camera_hfov': ...})
        use_cropped_3rd: bool, 是否使用预裁剪的3rd view图像
        bbox_pkl_dir: str, 预载bbox的pkl目录
    
    Returns:
        data_list: list of dict
    """
    print("\n" + "=" * 80)
    print("🔄 处理双视角数据（含Bbox预计算）")
    print("=" * 80)
    print(f"   Batch size: {batch_size} (GPU加速)")
    
    # ⭐ 检查是否使用增量模式
    if existing_bbox_map:
        print(f"   ✨ 增量模式: 复用 {len(existing_bbox_map)} 个已有bbox")
        
    # ⭐ 检查是否使用预裁剪模式
    loaded_bbox_pkls = {}
    if use_cropped_3rd:
        print(f"   ✨ 预裁剪模式: 使用 {bbox_pkl_dir} 中的bbox信息，禁用检测器")
        print(f"   ⚠️  注意: 在预裁剪模式下，--bbox_ratio ({bbox_ratio}) 将被忽略，使用PKL中保存的框")
        if bbox_pkl_dir is None:
             bbox_pkl_dir = third_img_dir # Default to image dir
    else:
        print(f"   📏 检测比例 (bbox_ratio): {bbox_ratio}")
    
    # 尝试从checkpoint恢复
    start_idx = 0
    data_list = []
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"\n📂 发现checkpoint文件: {checkpoint_path}")
        try:
            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)
            
            data_list = checkpoint_data.get('data_list', [])
            start_idx = checkpoint_data.get('processed_count', 0)
            
            print(f"   ✅ 已恢复 {len(data_list)} 条数据")
            print(f"   📍 将从第 {start_idx} 帧开始继续处理")
            print(f"   ⏭️  剩余 {len(paired_images) - start_idx} 帧")
        except Exception as e:
            print(f"   ⚠️  加载checkpoint失败: {e}")
            print(f"   🔄 将从头开始处理")
            start_idx = 0
            data_list = []
    else:
        print(f"   📍 从头开始处理")
    
    processed_count = start_idx
    skipped_count = 0
    bbox_failed_count = 0
    bbox_quality_stats = []
    
    # 可视化准备
    if visualize and vis_output_dir:
        os.makedirs(vis_output_dir, exist_ok=True)
        # 随机选择20个进行可视化
        num_vis = 20
        total_len = len(paired_images)
        actual_num_vis = min(num_vis, total_len)
        vis_indices = set(random.sample(range(total_len), actual_num_vis))
        print(f"   ✨ 可视化准备: 随机选择 {actual_num_vis} 个索引进行 debug 渲染")
        print(f"   Visualization output: {vis_output_dir}")
    else:
        vis_indices = set()
    
    # checkpoint目录
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    # 只处理未处理的部分
    remaining_images = paired_images[start_idx:]
    
    # ⭐ 增量bbox检测：检查哪些图片需要重新检测
    print("\n" + "=" * 80)
    print("🔍 准备bbox检测/加载")
    print("=" * 80)
    
    # 构建映射：索引 -> bbox数据 (None表示需要检测 或 在循环中加载)
    bbox_results = []
    
    if not use_cropped_3rd:
        images_to_detect = []
        detect_indices = []
        
        
        for idx, pair in enumerate(remaining_images):
            # Use relative path for reading from source dir, but check cache with both keys if needed
            img_path_key = pair['3rd_path'] # Key in PKL (might be prefixed)
            img_rel_path = pair.get('3rd_rel_path', pair['3rd_path']) # Path in source dir
            
            # 检查是否有缓存的bbox
            # Try both the new key (prefixed) and the original key (unprefixed)
            cached_bbox = None
            if existing_bbox_map:
                if img_path_key in existing_bbox_map:
                    cached_bbox = existing_bbox_map[img_path_key]
                elif img_rel_path in existing_bbox_map:
                    cached_bbox = existing_bbox_map[img_rel_path]
                    
            if cached_bbox is not None:
                # 复用已有bbox
                bbox_results.append(cached_bbox)
            else:
                # 需要检测
                bbox_results.append(None)
                # Must use relative path to read from source directory
                images_to_detect.append(os.path.join(third_img_dir, img_rel_path))
                detect_indices.append(idx)
        
        reused_count = sum([1 for b in bbox_results if b is not None])
        new_detect_count = len(images_to_detect)
        
        print(f"   ✅ 复用已有bbox: {reused_count} 张")
        print(f"   🔍 需要检测新bbox: {new_detect_count} 张")
        
        # 批量检测新图片的bbox
        if new_detect_count > 0:
            print(f"\n   🚀 开始批量检测新图片bbox...")
            all_new_bboxes = []
            
            for batch_start in tqdm(range(0, len(images_to_detect), batch_size), desc="Detecting new bboxes"):
                batch_end = min(batch_start + batch_size, len(images_to_detect))
                batch_paths = images_to_detect[batch_start:batch_end]
                
                batch_bboxes = detect_person_bbox_batch(detector, batch_paths, conf_thr=conf_thr, device=device, detector_config=detector_config)
                all_new_bboxes.extend(batch_bboxes)
            
            # 将新检测的bbox填入结果列表
            for det_idx, bbox_raw in zip(detect_indices, all_new_bboxes):
                # 需要处理 bbox_raw（XYXY格式）并封装为与缓存格式一致的结构
                # 注意：此时还未经过 process_bbox，所以只存储原始检测结果
                # 真正的 process_bbox 会在下面的主循环中统一处理
                bbox_results[det_idx] = {'bbox_3rd_raw': bbox_raw, 'bbox_3rd': None, 'bbox_quality': None}
            
            print(f"   ✅ 新bbox检测完成!")
        else:
            print(f"   ✨ 全部bbox已缓存，跳过检测!")
            
    else:
        # 使用预裁剪图像，跳过检测，直接占位
        bbox_results = [None] * len(remaining_images)
        print("   ✨ 预裁剪模式: 跳过检测器，bbox将在主循环中从pkl加载")
    
    # 现在逐帧处理数据和关节（所有关节都重新计算）
    print("\n" + "=" * 80)
    print("🔄 处理关节数据（重新计算所有关节GT）")
    print("=" * 80)
    
    for idx, (pair, bbox_data) in enumerate(tqdm(zip(remaining_images, bbox_results), desc="Processing frames", initial=start_idx, total=len(paired_images))):
        seq_num = pair['seq_num']
        frame_num = pair['frame_num']
        
        # 检查序列数据是否存在
        if seq_num not in seq_data_dict:
            skipped_count += 1
            continue
        
        seq_data = seq_data_dict[seq_num]
        frame_id = int(frame_num)
        
        # ⭐ Frame Alignment Fix: Image Frame ID corresponds to GT Frame ID + 1
        # Verification showed that offset +1 gives the correct alignment between image and GT.
        gt_frame_id = frame_id + 1
        
        # 检查帧号是否有效
        if gt_frame_id >= len(seq_data['poses']):
            skipped_count += 1
            continue
        
        # 提取该帧的SMPLX参数
        gender = seq_data['gender']
        if gender not in ['male', 'female']:
            skipped_count += 1
            continue
        
        # BEDLAM poses结构（165维，per frame）：
        # [0:3]   = global_orient副本（冗余，使用单独的global_ori字段）
        # [3:66]  = body_pose (63维, 21个body joints * 3)
        # [66:69] = jaw_pose (3维)
        # [69:72] = left_eye_pose (3维)
        # [72:75] = right_eye_pose (3维)
        # [75:120] = left_hand_pose (45维, MANO PCA系数)
        # [120:165] = right_hand_pose (45维, MANO PCA系数)
        poses_frame = seq_data['poses'][gt_frame_id].astype(np.float32)
        
        # ⭐ 构建global_orient：结合NPZ数据和CSV的Yaw旋转
        # 1. 从NPZ获取原始global_orient (3,) - 轴角表示
        global_orient_npz = seq_data['global_ori'][gt_frame_id].astype(np.float32)  # shape: (3,)
        
        # 2. 如果有yaw_map，修正global_orient（正确的旋转叠加方法）
        # ⚠️ 注意：seq_num是'000000'，yaw_map的key是'seq_000000'
        seq_key = f"seq_{seq_num}"  # 添加前缀
        
        # ⭐ 提前获取渲染参数 (init_position, init_yaw) 用于修正 transl
        init_position = None
        init_yaw = None
        camera_hfov = None
        
        if render_params and seq_key in render_params:
            seq_render_params = render_params[seq_key]
            init_position = seq_render_params['init_position']
            init_yaw = seq_render_params['yaw']
            camera_hfov = seq_render_params['camera_hfov']
        elif yaw_map and seq_key in yaw_map:
            init_position = np.array([0.0, 0.0, 0.0])
            init_yaw = yaw_map[seq_key]
            camera_hfov = 65.470451
            
        if init_yaw is not None:
            yaw_degrees = init_yaw
            yaw_offset_rad = convert_yaw_to_global_orient_y(yaw_degrees)
            
            # ✅ 正确方法：通过旋转矩阵叠加
            # global_orient是轴角表示（axis-angle），不能直接修改单个维度
            # 必须转换为旋转矩阵，进行矩阵乘法，再转回轴角
            
            # Step 1: 将原始global_orient（轴角）转换为旋转矩阵
            from scipy.spatial.transform import Rotation as R
            R_original = R.from_rotvec(global_orient_npz)  # 轴角 -> Rotation对象
            
            # Step 2: 构建Yaw旋转矩阵（绕Y轴旋转）
            R_yaw = R.from_rotvec([0, yaw_offset_rad, 0])  # Y轴旋转
            
            # Step 3: 旋转矩阵相乘（先应用原始旋转，再应用Yaw旋转）
            # 注意：旋转顺序很重要！这里是 R_yaw * R_original
            R_combined = R_yaw * R_original
            
            # Step 4: 转换回轴角表示
            global_orient_corrected = R_combined.as_rotvec().astype(np.float32)
            
        else:
            # 没有Yaw信息，使用原始值
            global_orient_corrected = global_orient_npz
            print(f"   ⚠️  Error: Missing Yaw info for sequence seq_{seq_num}, cannot correct global_orient!")
            exit(1)
        
        # ⭐ 修正 transl (使其与 global_orient 对齐)
        transl_orig = seq_data['trans'][gt_frame_id].astype(np.float32)
        if init_position is not None and init_yaw is not None:
             # Calculate corrected translation
             # 1. SMPLX -> Unreal (Swap YZ)
             t_unreal = smplx_to_unreal_coords(transl_orig)
             # 2. Apply Yaw (Left Hand Z-axis rotation)
             t_rotated = apply_yaw_rotation_lefthand(t_unreal, init_yaw)
             # 3. Add Init Position
             t_world = t_rotated + init_position
             # 4. Unreal -> SMPLX (Swap YZ back)
             transl_corrected = smplx_to_unreal_coords(t_world) # SwapYZ is symmetric
        else:
             transl_corrected = transl_orig

        # ⭐⭐ 存储用的smplx_params（使用修正后的global_orient和transl）
        # ========================================================================
        smplx_params = {
            'body_pose': poses_frame[3:66],          # (63,) 身体姿势
            'betas': seq_data['betas'].astype(np.float32),
            'global_orient': global_orient_corrected,  # ⭐ 使用修正后的global_orient（用于存储）
            'transl': transl_corrected,                # ⭐ 使用修正后的transl（用于存储）
            'jaw_pose': poses_frame[66:69],          # (3,) 下巴姿势
            'left_eye_pose': poses_frame[69:72],     # (3,) 左眼姿势
            'right_eye_pose': poses_frame[72:75],    # (3,) 右眼姿势
            'left_hand_pose': poses_frame[75:120],   # (45,) 左手PCA - 修复ring finger！
            'right_hand_pose': poses_frame[120:165], # (45,) 右手PCA - 修复ring finger！
        }
        
        # ⭐ 计算6D连续旋转表示（用于训练时更稳定的旋转预测）
        # 将轴角表示转换为6D连续表示，避免轴角在±π附近的不连续性
        global_orient_6d = axis_angle_to_6d(global_orient_corrected)  # (3,) -> (6,)
        body_pose_6d = convert_body_pose_to_6d(poses_frame[3:66])     # (63,) -> (126,)
        
        # ========================================================================
        # ⭐⭐ Method B - 正确的3D joints计算逻辑 ⭐⭐
        # 1. 用原始参数FK得到joints和vertices（SMPLX坐标系）
        # 2. 对所有joints和vertices应用完整的世界变换
        # ========================================================================
        
        # SMPLX前向传播获取3D关节（使用原始参数，不包含Yaw和InitPos）
        try:
            smplx_model = smplx_models[gender]
            
            # ⭐ 使用原始的global_orient和transl进行FK
            smplx_params_for_fk = {
                'body_pose': poses_frame[3:66],
                'betas': seq_data['betas'].astype(np.float32),
                'global_orient': global_orient_npz,  # ⭐ 使用原始值（不含Yaw修正）
                'transl': transl_orig,               # ⭐ 使用原始值（不含Yaw和InitPos）
                'jaw_pose': poses_frame[66:69],
                'left_eye_pose': poses_frame[69:72],
                'right_eye_pose': poses_frame[72:75],
                'left_hand_pose': poses_frame[75:120],
                'right_hand_pose': poses_frame[120:165],
            }
            
            joints_3d_smplx, vertices_smplx = smplx_forward(smplx_model, smplx_params_for_fk, device)
            
            # ⭐⭐ 对所有joints应用完整的世界变换（Method B）
            # Step 1: SMPLX -> Unreal
            joints_3d_unreal = smplx_to_unreal_coords(joints_3d_smplx)  # (127, 3)
            
            # Step 2: Apply Yaw rotation (Left-hand Z-axis)
            if init_yaw is not None:
                joints_3d_rotated = apply_yaw_rotation_lefthand(joints_3d_unreal, init_yaw)  # (127, 3)
            else:
                joints_3d_rotated = joints_3d_unreal
            
            # Step 3: Add Init Position
            if init_position is not None:
                joints_3d_world = joints_3d_rotated + init_position  # (127, 3)
            else:
                joints_3d_world = joints_3d_rotated
            
            # ⭐⭐ 对所有vertices应用相同的世界变换（用于hand visibility计算）
            vertices_unreal = smplx_to_unreal_coords(vertices_smplx)  # (10475, 3)
            if init_yaw is not None:
                vertices_rotated = apply_yaw_rotation_lefthand(vertices_unreal, init_yaw)
            else:
                vertices_rotated = vertices_unreal
            if init_position is not None:
                vertices_world = vertices_rotated + init_position  # (10475, 3)
            else:
                vertices_world = vertices_rotated
            
            # 现在joints_3d_world和vertices_world都在同一个世界坐标系中
            # 可以直接用于2D投影和visibility计算
            
            # 提取关节（基于世界坐标的joints）
            # 注意：我们需要转换回以Pelvis为原点的local坐标用于存储
            pelvis_world = joints_3d_world[0]  # Pelvis在世界坐标系中的位置
            
            # Mo2Cap2子集（以Pelvis为原点）
            mo2cap2_indices = [0, 1, 2, 4, 5, 7, 8, 10, 11, 15, 16, 17, 18, 19, 20, 21]
            mo2cap2_joints = joints_3d_world[mo2cap2_indices] - pelvis_world  # (16, 3) local
            
            # Body joints (0-24, 以Pelvis为原点)
            smplx_body_joints = joints_3d_world[:25] - pelvis_world  # (25, 3)
            
            # Left hand (25-39, 以left_wrist为原点)
            left_wrist_world = joints_3d_world[20]  # Left wrist index 20
            left_hand_local_joints = joints_3d_world[25:40] - left_wrist_world  # (15, 3)
            
            # Right hand (40-54, 以right_wrist为原点)
            right_wrist_world = joints_3d_world[21]  # Right wrist index 21
            right_hand_local_joints = joints_3d_world[40:55] - right_wrist_world  # (15, 3)
            
            # Wholebody (55个关节，以Pelvis为原点，已弃用但保留兼容性)
            wholebody_joints = joints_3d_world[:55] - pelvis_world  # (55, 3)
            
        except Exception as e:
            print(f"\n❌ Error in SMPLX forward for {pair['3rd_path']}: {e}")
            skipped_count += 1
            continue
        
        # ========== ⭐⭐ 新增：计算3rd view的2D关节位置GT ⭐⭐ ==========
        joints_2d_3rd = None
        
        # 用于投影的各个参数
        # 如果是预裁剪模式，必须投影到原大图尺寸（2560x1440）
        # 否则默认使用 1280x720
        proj_img_w = 2560 if use_cropped_3rd else 1280
        proj_img_h = 1440 if use_cropped_3rd else 720
        
        if init_position is not None:
            try:
                # ⭐ 使用已经变换到世界坐标系的前55个关节（Method B）
                # joints_3d_world已经包含了: SMPLX->Unreal->Yaw->+InitPos
                joints_world_for_projection = joints_3d_world[:55]  # (55, 3)
                
                # 1. World -> Camera (joints已经在世界坐标系中，直接转换)
                camera_pos_3rd = np.array([0.0, 0.0, 1.00])
                joints_camera = world_to_camera_coords_3rd(joints_world_for_projection, camera_pos_3rd)
                
                # 2. Camera -> Image (Pinhole projection)
                joints_2d_3rd = project_camera_to_image_3rd(
                    joints_camera, 
                    camera_hfov, 
                    image_width=proj_img_w, 
                    image_height=proj_img_h
                )
                    
            except Exception as e:
                print(f"\n⚠️  Warning: Failed to compute 2D joints for {pair['3rd_path']}: {e}")
                import traceback
                traceback.print_exc()
                joints_2d_3rd = None
        
        # ========== ⭐⭐ 新增：计算Ego view的2D关节位置GT (Fisheye) ⭐⭐ ==========
        joints_2d_ego = None
        if True: # Always compute if SMPLX is available
            try:
                # ⭐⭐⭐ 关键修正：Ego view与world transform完全无关 ⭐⭐⭐
                # Ego camera绑定在head上，是相对于body的local计算
                # 因此直接使用SMPLX FK输出（joints_3d_smplx, vertices_smplx），不做任何world transform
                
                # 1. Get Head Rotation in SMPLX Frame 
                # 使用与FK相同的参数
                bp = smplx_params_for_fk['body_pose'].reshape(-1)
                go_val = smplx_params_for_fk['global_orient'].reshape(-1)
                
                R_head_smplx = get_head_rotation_matrix(bp, global_orient=go_val) # (3, 3) in SMPLX frame
                
                # 2. Head Position in SMPLX Frame (从FK输出中提取)
                head_pos_smplx = joints_3d_smplx[15]  # (3,) in SMPLX frame
                
                # 3. Compute Camera Extrinsics in SMPLX Frame (不做任何坐标系变换！)
                # compute_ego_camera_extrinsics期望的head_rot定义了head的local frame
                # 直接使用SMPLX坐标系下的head pos和rotation
                R_w2c_ego, T_w2c_ego = compute_ego_camera_extrinsics(
                    head_pos_smplx.reshape(1, 3), 
                    R_head_smplx.reshape(1, 3, 3)
                )
                R_w2c_ego = R_w2c_ego[0] # (3, 3)
                T_w2c_ego = T_w2c_ego[0] # (3,)
                
                # 4. Transform Joints to Camera Frame
                # 使用SMPLX坐标系下的joints（不是world坐标系）
                joints_3d_subset_smplx = joints_3d_smplx[:55]  # (55, 3) in SMPLX frame
                joints_cam_ego = np.dot(joints_3d_subset_smplx, R_w2c_ego.T) + T_w2c_ego # (55, 3)
                
                # 5. Project to 2D (Fisheye)
                if 'ego_img_w' not in locals():
                    ego_img_rel_path = pair.get('pov_rel_path', pair['pov_path'])
                    ego_img_path = os.path.join(pov_img_dir, ego_img_rel_path)
                    try:
                        from PIL import Image
                        with Image.open(ego_img_path) as img_pil:
                            ego_img_w, ego_img_h = img_pil.size
                    except:
                        ego_img_w, ego_img_h = 1024, 1024
                
                joints_2d_ego = project_fisheye_ego(joints_cam_ego, img_w=ego_img_w, img_h=ego_img_h) # (55, 2)
                
            except Exception as e:
                print(f"\n⚠️  Warning: Failed to compute Ego 2D joints for {pair['pov_path']}: {e}")
                import traceback
                traceback.print_exc()
                joints_2d_ego = None

        # ========== 处理bbox（支持缓存复用和新检测） ==========
        img_rel_path = pair.get('3rd_rel_path', pair['3rd_path'])
        img_path = os.path.join(third_img_dir, img_rel_path)
        
        bbox_processed = None
        bbox_raw = None
        bbox_quality = 0.0
        
        # 1. 确定 BBox (Global) 和 图像尺寸
        if use_cropped_3rd:
            # ⭐ 预裁剪模式：从PKL读取BBox
            if seq_num not in loaded_bbox_pkls:
                if bbox_pkl_dir is None: bbox_pkl_dir = third_img_dir
                pkl_name = f"seq_{seq_num}_bounding_boxes.pkl"
                pkl_path = os.path.join(bbox_pkl_dir, pkl_name)
                try:
                    with open(pkl_path, 'rb') as f:
                        loaded_bbox_pkls[seq_num] = pickle.load(f)
                except Exception as e:
                    print(f"Error loading bbox pkl {pkl_path}: {e}")
                    loaded_bbox_pkls[seq_num] = {}
            
            # 构造Key并获取
            key = f"seq_{seq_num}_{frame_num}.png"
            bbox_info = loaded_bbox_pkls[seq_num].get(key)
            
            if bbox_info:
                bbox_processed = bbox_info['bbox'].astype(np.float32)
                # bbox_raw 可能是 xyxy，也可能是 xywh，这里假设是 xyxy (standard for raw)
                bbox_raw = bbox_info.get('bbox_raw')
                if bbox_raw is not None:
                     bbox_raw = bbox_raw.astype(np.float32)
                else:
                     x, y, w, h = bbox_processed
                     bbox_raw = np.array([x, y, x+w, y+h, 1.0], dtype=np.float32)
                bbox_quality = 1.0
                
                # 获取 Crop Size (用于后续手部bbox计算)
                if 'crop_shape' in bbox_info:
                    img_h, img_w = bbox_info['crop_shape'] # (h, w)
                else:
                    img_w, img_h = 256, 256 # Fallback
            else:
                print(f"Warning: Missing bbox for {key}")
                bbox_processed = np.array([0, 0, 256, 256], dtype=np.float32)
                bbox_raw = np.array([0, 0, 256, 256, 0.0], dtype=np.float32)
                img_w, img_h = 256, 256

        else:
            # ⭐ 标准模式：检测或复用
            # 判断是否需要读取图片尺寸
            # 如果从缓存加载bbox且不需要读取图片，img_w/img_h 未定义
            # 但后续手部BBox计算需要它们，所以必须读取/定义
            if bbox_data is None or 'bbox_3rd' not in bbox_data:
                 # 需要检测，必须读取图片
                try:
                    from PIL import Image
                    with Image.open(img_path) as img_pil:
                        img_w, img_h = img_pil.size
                except Exception as e:
                    print(f"\n❌ Error reading image size for {pair['3rd_path']}: {e}")
                    skipped_count += 1
                    continue
            else:
                # 从缓存加载，尝试按需读取尺寸
                # 为了性能，可以硬编码1280x720 (BEDLAM标准)，或者读取
                # 这里为了准确，如果没定义就读取
                if 'img_w' not in locals():
                    try:
                        from PIL import Image
                        with Image.open(img_path) as img_pil:
                            img_w, img_h = img_pil.size
                    except:
                        img_w, img_h = 1280, 720
                        
            # BBox逻辑
            if bbox_data is None:
                # Fallback
                bbox_raw = np.array([0, 0, img_w, img_h, 0.0], dtype=np.float32)
                bbox_failed_count += 1
                bbox_processed = None
                bbox_quality = 0.0
            
            elif bbox_data.get('bbox_3rd') is not None:
                # 复用
                bbox_processed = bbox_data['bbox_3rd']
                bbox_raw = bbox_data.get('bbox_3rd_raw')
                bbox_quality = bbox_data.get('bbox_quality', 0.0)
                if bbox_raw is None:
                    x, y, w, h = bbox_processed
                    bbox_raw = np.array([x, y, x+w, y+h, 1.0], dtype=np.float32)
            
            else:
                # 检测
                bbox_raw = bbox_data.get('bbox_3rd_raw')
                if bbox_raw is None:
                    bbox_raw = np.array([0, 0, img_w, img_h, 0.0], dtype=np.float32)
                    bbox_failed_count += 1
                
                bbox_xywh = xyxy_to_xywh(bbox_raw)
                bbox_processed = process_bbox(bbox_xywh, img_w, img_h, ratio=bbox_ratio, aspect_ratio=192/256)
                
                if bbox_processed is None:
                    margin = 0.1
                    bbox_processed = np.array([img_w * margin, img_h * margin, img_w * (1 - 2 * margin), img_h * (1 - 2 * margin)], dtype=np.float32)
                
                bbox_quality = assess_bbox_quality(bbox_processed, (img_h, img_w))
                
        # 2. 如果是裁剪模式，修正 2D Joints 到局部坐标(Crop Space)
        if use_cropped_3rd and joints_2d_3rd is not None and bbox_processed is not None:
             bx, by, bw, bh = bbox_processed
             valid_mask = joints_2d_3rd[:, 0] != -1
             joints_2d_3rd[valid_mask, 0] -= bx
             joints_2d_3rd[valid_mask, 1] -= by
             
        # ========== ⭐⭐ 新增：计算手部遮挡可见性 (Hand Visibility) ⭐⭐ ==========
        hand_vis_3rd = {'left': 0.0, 'right': 0.0}
        hand_vis_ego = {'left': 0.0, 'right': 0.0}
        
        try:
            # ⭐⭐ 重要修改：
            # - 3rd view: 使用world坐标系的vertices_world和joints_3d_world
            # - Ego view: 使用SMPLX坐标系的vertices_smplx和joints_3d_smplx（与ego 2D投影一致）
            
            # Ego params - 使用SMPLX坐标系下计算的camera extrinsics
            R_w2c_ego_val = R_w2c_ego if 'R_w2c_ego' in locals() else None
            T_w2c_ego_val = T_w2c_ego if 'T_w2c_ego' in locals() else None
            ego_w_val = ego_img_w if 'ego_img_w' in locals() else 1024
            ego_h_val = ego_img_h if 'ego_img_h' in locals() else 1024
            
            # 3rd view params  
            cam_hfov_val = camera_hfov if 'camera_hfov' in locals() else None
            
            # ⭐ Choose image dimensions for visibility check
            # In cropped mode, we project to full high-res image then check against crop
            vis_img_w = 2560 if use_cropped_3rd else 1280
            vis_img_h = 1440 if use_cropped_3rd else 720
            crop_bbox_val = bbox_processed if use_cropped_3rd else None
            
            # ⭐ 分别计算3rd view和ego view的visibility
            # 3rd view使用world坐标系（vertices_world, joints_3d_world）
            # Ego view使用SMPLX坐标系（vertices_smplx, joints_3d_smplx）
            hand_vis_3rd, hand_vis_ego, _, _ = compute_hand_visibility(
                vertices=vertices_world,        # ⭐ 3rd view用world坐标系
                joints_3d=joints_3d_world,      # ⭐ 3rd view用world坐标系
                init_position=None,             # ⭐ 不再需要，已经应用过了
                init_yaw=None,                  # ⭐ 不再需要，已经应用过了
                camera_hfov=cam_hfov_val,
                R_yaw_inv=None,                 # ⭐ 不再需要
                transl=None,                    # ⭐ 不再需要
                R_w2c_ego=R_w2c_ego_val,        # ⭐ 使用SMPLX坐标系下的ego camera
                T_w2c_ego=T_w2c_ego_val,        # ⭐ 使用SMPLX坐标系下的ego camera
                ego_img_w=ego_w_val,
                ego_img_h=ego_h_val,
                # ⭐⭐ 关键：为ego view单独传入SMPLX坐标系的数据
                vertices_ego=vertices_smplx,    # ⭐ Ego view用SMPLX坐标系
                joints_3d_ego=joints_3d_smplx,  # ⭐ Ego view用SMPLX坐标系
                third_img_w=vis_img_w,          # ⭐ Pass correct dims
                third_img_h=vis_img_h,          # ⭐ Pass correct dims
                third_crop_bbox=crop_bbox_val   # ⭐ Pass crop bbox
            )
            
        except Exception as e:
            print(f"Warning: Hand visibility computation failed: {e}")
            import traceback
            traceback.print_exc()
        
        # ========== ⭐⭐ 新增：计算手部 BBox (Dynamic Size) ⭐⭐ ==========
        left_hand_bbox = None
        right_hand_bbox = None
        left_hand_bbox_norm = None
        right_hand_bbox_norm = None
        
        # 确保有图像尺寸（如果从缓存加载bbox，可能没有读取图片）
        if 'img_w' not in locals():
            img_w = 1280
        if 'img_h' not in locals():
            img_h = 720
        
        # ⭐⭐ 原始3rd view分辨率用于归一化
        orig_3rd_w = 2560
        orig_3rd_h = 1440
        
        # ⭐⭐ 需要保存原图坐标的2D joints用于hand bbox计算
        # 如果是cropped模式，joints_2d_3rd已经被转换为crop坐标了
        # 需要用原图坐标来计算hand bbox
        if joints_2d_3rd is not None:
            if use_cropped_3rd and bbox_processed is not None:
                # 还原为原图坐标
                bx, by, bw, bh = bbox_processed
                joints_2d_3rd_orig = joints_2d_3rd.copy()
                valid_mask = joints_2d_3rd_orig[:, 0] != -1
                joints_2d_3rd_orig[valid_mask, 0] += bx
                joints_2d_3rd_orig[valid_mask, 1] += by
            else:
                joints_2d_3rd_orig = joints_2d_3rd
            
            # Left Hand: Wrist 20, Fingers 25-39
            left_hand_bbox = compute_hand_bbox_dynamic(
                joints_2d_3rd_orig[20], joints_2d_3rd_orig[25:40], orig_3rd_w, orig_3rd_h, expansion_ratio=hand_bbox_ratio
            )
            
            # Right Hand: Wrist 21, Fingers 40-54
            right_hand_bbox = compute_hand_bbox_dynamic(
                joints_2d_3rd_orig[21], joints_2d_3rd_orig[40:55], orig_3rd_w, orig_3rd_h, expansion_ratio=hand_bbox_ratio
            )
            
            # ⭐⭐ 归一化hand bbox到原图坐标
            left_hand_bbox_norm = normalize_hand_bbox_3rd(left_hand_bbox, orig_3rd_w, orig_3rd_h)
            right_hand_bbox_norm = normalize_hand_bbox_3rd(right_hand_bbox, orig_3rd_w, orig_3rd_h)
        
        # ⭐⭐ 归一化human bbox到原图坐标
        bbox_3rd_norm = None
        if bbox_processed is not None:
            bbox_3rd_norm = normalize_bbox_3rd(bbox_processed, orig_3rd_w, orig_3rd_h)

        # ========== ⭐⭐ 新增：计算Ego view的手部 BBox (Equidistant theta/phi) ⭐⭐ ==========
        bbox_ego_left_hand = None
        bbox_ego_right_hand = None
        bbox_ego_left_hand_equid = None
        bbox_ego_right_hand_equid = None
        
        if joints_2d_ego is not None:
            # Ensure we have ego image dimensions
            if 'ego_img_w' not in locals():
                ego_img_w, ego_img_h = 1024, 1024 # Default fallback
            
            ego_f = 326.0  # Equidistant focal length
            
            # ⭐⭐ 使用Equidistant模型计算手部BBox (theta/phi)
            bbox_ego_left_hand_equid = compute_equidistant_hand_bbox(
                joints_2d_ego[20], joints_2d_ego[25:40], ego_img_w, ego_img_h, f=ego_f, 
                expansion_ratio=hand_bbox_ratio
            )
            
            bbox_ego_right_hand_equid = compute_equidistant_hand_bbox(
                joints_2d_ego[21], joints_2d_ego[40:55], ego_img_w, ego_img_h, f=ego_f, 
                expansion_ratio=hand_bbox_ratio
            )
            
            # ⭐ 同时保留传统的像素bbox用于兼容性
            if bbox_ego_left_hand_equid is not None:
                bbox_ego_left_hand = bbox_ego_left_hand_equid['pixel_bbox']
            else:
                bbox_ego_left_hand = compute_hand_bbox_dynamic(
                    joints_2d_ego[20], joints_2d_ego[25:40], ego_img_w, ego_img_h, expansion_ratio=hand_bbox_ratio
                )
            
            if bbox_ego_right_hand_equid is not None:
                bbox_ego_right_hand = bbox_ego_right_hand_equid['pixel_bbox']
            else:
                bbox_ego_right_hand = compute_hand_bbox_dynamic(
                    joints_2d_ego[21], joints_2d_ego[40:55], ego_img_w, ego_img_h, expansion_ratio=hand_bbox_ratio
                )
        
        # ========== ⭐⭐ 计算Ego Camera Pose (用于GT) ⭐⭐ ==========
        ego_camera_pose = None
        if 'R_w2c_ego' in locals() and R_w2c_ego is not None:
            # Camera position in SMPLX frame: -R^T * T
            cam_pos = -np.dot(R_w2c_ego.T, T_w2c_ego)
            # Camera rotation: convert R_w2c to axis-angle for storage
            from scipy.spatial.transform import Rotation as RotScipy
            cam_rot_rotvec = RotScipy.from_matrix(R_w2c_ego).as_rotvec()
            
            ego_camera_pose = {
                'position': cam_pos.astype(np.float32),  # (3,) - SMPLX坐标系下的相机位置
                'rotation_w2c': R_w2c_ego.astype(np.float32),  # (3, 3) - World to Camera旋转矩阵
                'rotation_rotvec': cam_rot_rotvec.astype(np.float32),  # (3,) - 轴角表示
                'translation_w2c': T_w2c_ego.astype(np.float32),  # (3,) - World to Camera平移
            }

        bbox_quality_stats.append(bbox_quality)
        
        # 可视化（可选，只在需要时读取完整图片）
        if visualize and vis_output_dir and (processed_count + start_idx) in vis_indices:
            # ⚠️ 只有在可视化时才读取完整图片（避免性能损失）
            img = cv2.imread(img_path)
            if img is not None:
                vis_img = img.copy()
                
                # 画原始检测框（红色）
                x1, y1, x2, y2 = bbox_raw[:4].astype(int)
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(vis_img, f'Raw: {bbox_raw[4]:.2f}', 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                # 画处理后的框（绿色）
                x, y, w, h = bbox_processed.astype(int)
                cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(vis_img, f'Processed (Q={bbox_quality:.2f})', 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # ⭐⭐ Visualize 2D Joints ⭐⭐
                if joints_2d_3rd is not None:
                    for j_idx, joint in enumerate(joints_2d_3rd):
                        jx, jy = joint
                        if jx >= 0 and jy >= 0:
                            # Draw circle (Red for joints)
                            cv2.circle(vis_img, (int(jx), int(jy)), 4, (0, 0, 255), -1)
                
                # 保存
                vis_path = os.path.join(vis_output_dir, f"vis_{os.path.basename(pair['3rd_path'])}")
                cv2.imwrite(vis_path, vis_img)
                
                # ⭐⭐ Visualize Ego View (Optional) ⭐⭐
                if joints_2d_ego is not None:
                    ego_img_rel_path = pair.get('pov_rel_path', pair['pov_path'])
                    ego_img_path = os.path.join(pov_img_dir, ego_img_rel_path)
                    if os.path.exists(ego_img_path):
                        ego_img = cv2.imread(ego_img_path)
                        if ego_img is not None:
                            # Draw joints
                            for j_idx, joint in enumerate(joints_2d_ego):
                                jx, jy = joint
                                if jx >= 0 and jy >= 0:
                                    cv2.circle(ego_img, (int(jx), int(jy)), 4, (0, 255, 255), -1) # Yellow
                            
                            # Draw Hand BBoxes
                            if bbox_ego_left_hand is not None:
                                x, y, w, h = bbox_ego_left_hand.astype(int)
                                cv2.rectangle(ego_img, (x, y), (x+w, y+h), (0, 255, 0), 2) # Green
                                cv2.putText(ego_img, 'L_Hand', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                                
                            if bbox_ego_right_hand is not None:
                                x, y, w, h = bbox_ego_right_hand.astype(int)
                                cv2.rectangle(ego_img, (x, y), (x+w, y+h), (0, 0, 255), 2) # Red
                                cv2.putText(ego_img, 'R_Hand', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                                
                            vis_ego_path = os.path.join(vis_output_dir, f"vis_ego_{os.path.basename(pair['pov_path'])}")
                            cv2.imwrite(vis_ego_path, ego_img)
        
        # 构建数据项
        data_item = {
            'pov_img_path': pair['pov_path'],
            '3rd_img_path': pair['3rd_path'],
            
            # ⭐⭐ 新增：gender (从NPZ读取)
            'gender': gender,  # 'male' or 'female'
            
            # ⭐⭐ 3rd view Human BBox
            'bbox_3rd': bbox_processed.astype(np.float32),  # 处理后的bbox (XYWH, 原图坐标)
            'bbox_3rd_raw': bbox_raw.astype(np.float32),    # 原始检测结果 (XYXY + score)
            'bbox_3rd_norm': bbox_3rd_norm,                 # ⭐⭐ 归一化的bbox (center_x, center_y, width, height)
            
            # ⭐⭐ 3rd view Hand BBox (原图坐标，归一化)
            'left_hand_bbox_3rd': left_hand_bbox.astype(np.float32) if left_hand_bbox is not None else None,   # (XYWH)
            'right_hand_bbox_3rd': right_hand_bbox.astype(np.float32) if right_hand_bbox is not None else None, # (XYWH)
            'left_hand_bbox_3rd_norm': left_hand_bbox_norm,    # ⭐⭐ 归一化的左手bbox
            'right_hand_bbox_3rd_norm': right_hand_bbox_norm,  # ⭐⭐ 归一化的右手bbox
            
            # ⭐⭐ Ego view Hand BBox (像素坐标，兼容性)
            'bbox_ego_left_hand': bbox_ego_left_hand.astype(np.float32) if bbox_ego_left_hand is not None else None,
            'bbox_ego_right_hand': bbox_ego_right_hand.astype(np.float32) if bbox_ego_right_hand is not None else None,
            
            # ⭐⭐⭐ Ego view Hand BBox (Equidistant球面坐标: theta/phi)
            'bbox_ego_left_hand_equid': bbox_ego_left_hand_equid,   # dict: {theta_center, phi_center, delta_theta, ...}
            'bbox_ego_right_hand_equid': bbox_ego_right_hand_equid, # dict: {theta_center, phi_center, delta_theta, ...}
            
            # 可见性
            'left_hand_visibility_3rd': float(hand_vis_3rd['left']),
            'right_hand_visibility_3rd': float(hand_vis_3rd['right']),
            'left_hand_visibility_ego': float(hand_vis_ego['left']),
            'right_hand_visibility_ego': float(hand_vis_ego['right']),
            'bbox_quality': float(bbox_quality),
            
            # ⭐⭐ Ego Camera Pose (GT信息)
            'ego_camera_pose': ego_camera_pose,  # dict: {position, rotation_w2c, rotation_rotvec, translation_w2c}
            
            'depth_path': None,
            'seg_path': None,
            'mo2cap2_local_joints': mo2cap2_joints.astype(np.float32),
            
            # 关节表示
            'smplx_body_joints': smplx_body_joints.astype(np.float32),
            'left_hand_local_joints': left_hand_local_joints.astype(np.float32),
            'right_hand_local_joints': right_hand_local_joints.astype(np.float32),
            'wholebody_local_joints': wholebody_joints.astype(np.float32),
            
            'smplx_params': smplx_params,
            
            # 6D连续旋转表示
            'global_orient_6d': global_orient_6d.astype(np.float32),
            'body_pose_6d': body_pose_6d.astype(np.float32),
            
            # 2D关节GT
            'joints_2d_3rd': joints_2d_3rd.astype(np.float32) if joints_2d_3rd is not None else None,
            'joints_2d_ego': joints_2d_ego.astype(np.float32) if joints_2d_ego is not None else None,
        }
        
        data_list.append(data_item)
        processed_count += 1
        
        # 定期保存checkpoint
        if checkpoint_path and (processed_count % save_interval == 0):
            checkpoint_data = {
                'data_list': data_list,
                'processed_count': processed_count,
                'total_count': len(paired_images),
                'timestamp': os.path.getmtime(__file__) if os.path.exists(__file__) else 0,
            }
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            # 不打印太多，避免刷屏
            if processed_count % (save_interval * 5) == 0:
                print(f"\n💾 Checkpoint saved at {processed_count} frames")
    
    # 统计信息
    print(f"\n✅ Processing complete!")
    print(f"   Processed: {processed_count} frames")
    print(f"   Skipped: {skipped_count} frames")
    print(f"   Bbox detection failed: {bbox_failed_count} frames (used full image)")
    
    if len(bbox_quality_stats) > 0:
        print(f"\n📊 Bbox质量统计:")
        print(f"   平均质量: {np.mean(bbox_quality_stats):.3f}")
        print(f"   最小质量: {np.min(bbox_quality_stats):.3f}")
        print(f"   最大质量: {np.max(bbox_quality_stats):.3f}")
        print(f"   中位数: {np.median(bbox_quality_stats):.3f}")
        
        # 质量分布
        high_quality = sum([1 for q in bbox_quality_stats if q >= 0.8])
        medium_quality = sum([1 for q in bbox_quality_stats if 0.5 <= q < 0.8])
        low_quality = sum([1 for q in bbox_quality_stats if q < 0.5])
        
        print(f"   高质量 (≥0.8): {high_quality} ({high_quality/len(bbox_quality_stats)*100:.1f}%)")
        print(f"   中等质量 (0.5-0.8): {medium_quality} ({medium_quality/len(bbox_quality_stats)*100:.1f}%)")
        print(f"   低质量 (<0.5): {low_quality} ({low_quality/len(bbox_quality_stats)*100:.1f}%)")
    
    # ⭐⭐ 2D关节GT统计
    joints_2d_count = sum([1 for item in data_list if item.get('joints_2d_3rd') is not None])
    if joints_2d_count > 0:
        print(f"\n📊 2D关节GT统计:")
        print(f"   包含2D GT的帧数: {joints_2d_count} / {len(data_list)} ({joints_2d_count/len(data_list)*100:.1f}%)")
        
        # 统计可见关节数量
        visible_counts = []
        for item in data_list:
            joints_2d = item.get('joints_2d_3rd')
            if joints_2d is not None:
                # 统计不是[-1, -1]的关节数
                visible = np.sum((joints_2d[:, 0] >= 0) & (joints_2d[:, 1] >= 0))
                visible_counts.append(visible)
        
        if len(visible_counts) > 0:
            print(f"   平均可见关节数: {np.mean(visible_counts):.1f} / 55")
            print(f"   最小可见关节数: {np.min(visible_counts)}")
            print(f"   最大可见关关节数: {np.max(visible_counts)}")
            print(f"   中位数: {np.median(visible_counts):.1f}")
            
            # 统计可见率分布
            full_visible = sum([1 for c in visible_counts if c == 55])
            mostly_visible = sum([1 for c in visible_counts if 40 <= c < 55])
            partially_visible = sum([1 for c in visible_counts if 20 <= c < 40])
            few_visible = sum([1 for c in visible_counts if c < 20])
            
            print(f"   完全可见 (55/55): {full_visible} ({full_visible/len(visible_counts)*100:.1f}%)")
            print(f"   大部分可见 (40-54): {mostly_visible} ({mostly_visible/len(visible_counts)*100:.1f}%)")
            print(f"   部分可见 (20-39): {partially_visible} ({partially_visible/len(visible_counts)*100:.1f}%)")
            print(f"   少量可见 (<20): {few_visible} ({few_visible/len(visible_counts)*100:.1f}%)")
    else:
        print(f"\n⚠️  未计算2D关节GT（可能未提供CSV渲染参数）")
    
    return data_list


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Preprocess BEDLAM dual-view data with bbox')
    parser.add_argument('--pov_img_dir', type=str, required=True,
                        help='POV image directory')
    parser.add_argument('--third_img_dir', type=str, required=True,
                        help='3rd-person image directory')
    parser.add_argument('--smplx_dir', type=str, required=True,
                        help='SMPLX annotation directory (NPZ files)')
    parser.add_argument('--smplx_model_dir', type=str, required=True,
                        help='SMPLX model directory')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='Output PKL file path')
    parser.add_argument('--read_from_pkl', type=str, default=None,
                        help='⭐ Read from existing PKL to reuse bbox cache (incremental mode)')
    parser.add_argument('--csv_path', type=str, default=None,
                        help='⭐ CSV file path for Yaw rotation (e.g., be_seq_highbmi.csv)')
    parser.add_argument('--det_config', type=str, default=None,
                        help='MMDet detector config file')
    parser.add_argument('--det_checkpoint', type=str, default=None,
                        help='MMDet detector checkpoint file')
    parser.add_argument('--conf_thr', type=float, default=0.5,
                        help='Detection confidence threshold (default: 0.5)')
    parser.add_argument('--bbox_ratio', type=float, default=1.2,
                        help='Bbox expansion ratio (default: 1.2)')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU instead of GPU')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize bbox detection results (first 100 images)')
    parser.add_argument('--vis_output_dir', type=str, default='./bbox_visualizations',
                        help='Directory for bbox visualizations')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint if exists')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Checkpoint file path (default: auto-generated from output_pkl)')
    parser.add_argument('--save_interval', type=int, default=1000,
                        help='Save checkpoint every N frames (default: 1000)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for bbox detection (default: 1, use 8-16 for GPU acceleration)')
    parser.add_argument('--gpu_id', type=int, default=None,
                        help='Specific GPU ID to use (default: auto-select)')
    parser.add_argument('--symlink_root', type=str, default=None,
                        help='Root directory to create symlinks (e.g., data/bedlam_dual). Will create images_ego and images_3rd_crop subdirs.')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to process (for testing, default: process all)')
    parser.add_argument('--use_cropped_3rd', action='store_true',
                        help='⭐ Use pre-cropped 3rd view images. Skips detection and loads global bbox from pkl.')
    parser.add_argument('--bbox_pkl_dir', type=str, default=None,
                        help='Directory containing bbox pkl files (required if use_cropped_3rd is set, defaults to third_img_dir)')
    parser.add_argument('--hand_bbox_ratio', type=float, default=2.0,
                        help='⭐ Hand bbox expansion ratio (default: 2.0)')
    
    args = parser.parse_args()
    
    # 设置checkpoint路径
    if args.checkpoint_path is None:
        # 自动生成checkpoint文件名
        checkpoint_dir = os.path.join(os.path.dirname(args.output_pkl), 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_name = os.path.basename(args.output_pkl).replace('.pkl', '_checkpoint.pkl')
        args.checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    
    # 设置设备
    device = 'cpu' if args.cpu else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
        device = 'cpu'
    elif device == 'cuda' and args.gpu_id is not None:
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"   Using GPU: {args.gpu_id}")
    
    print("=" * 80)
    print("🚀 BEDLAM Dual-View数据预处理脚本（含Bbox）")
    print("=" * 80)
    print(f"   Device: {device}")
    print(f"   POV images: {args.pov_img_dir}")
    print(f"   3rd images: {args.third_img_dir}")
    print(f"   SMPLX annotations: {args.smplx_dir}")
    print(f"   SMPLX models: {args.smplx_model_dir}")
    print(f"   Detection conf threshold: {args.conf_thr}")
    print(f"   Bbox expansion ratio: {args.bbox_ratio}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Output: {args.output_pkl}")
    if args.read_from_pkl:
        print(f"   ⭐ Incremental mode: reading from {args.read_from_pkl}")
    if args.resume:
        print(f"   Resume: True")
        print(f"   Checkpoint: {args.checkpoint_path}")
    
    # ⭐ 步骤0: 加载已有bbox缓存（如果指定）
    existing_bbox_map = {}
    if args.read_from_pkl:
        existing_bbox_map = load_existing_bbox_map(args.read_from_pkl)
    
    # ⭐ 步骤0.5: 解析CSV获取渲染参数（Yaw、初始化位置、相机HFOV）
    render_params = {}
    yaw_map = {}  # 向后兼容
    if args.csv_path:
        render_params = parse_csv_render_params(args.csv_path)
        if render_params:
            print(f"   ✅ 成功加载 {len(render_params)} 个sequence的渲染参数（Yaw, init_position, camera_hfov）")
            # 提取yaw_map用于向后兼容
            yaw_map = {seq: params['yaw'] for seq, params in render_params.items()}
        else:
            print(f"   ⚠️  Warning: 未能从CSV加载渲染参数，将使用NPZ原始global_orient，且无法计算2D joints GT")
    else:
        print(f"   ⚠️  Warning: 未指定CSV文件，无法计算2D joints GT（需要相机HFOV和初始化位置信息）")
    
    # 步骤1: 扫描图片配对
    paired_images = scan_image_pairs(args.pov_img_dir, args.third_img_dir, args.symlink_root)
    
    # ⭐ 限制样本数量（用于测试）
    if args.max_samples is not None and args.max_samples < len(paired_images):
        print(f"   ⚠️  Testing mode: limiting to first {args.max_samples} samples (total: {len(paired_images)})")
        paired_images = paired_images[:args.max_samples]
    
    # 步骤2: 加载SMPLX标注
    seq_data_dict = load_smplx_annotations(args.smplx_dir, paired_images)
    
    # 步骤3: 加载SMPLX模型
    print("\n" + "=" * 80)
    print("📦 加载SMPLX模型")
    print("=" * 80)
    
    smplx_models = {}
    for gender in ['male', 'female']:
        print(f"   Loading {gender} model...")
        smplx_models[gender] = load_smplx_model(args.smplx_model_dir, gender, device)
    print("✅ SMPLX models loaded (male, female)")
    
    # ⭐ 步骤3.5: 检查是否需要初始化检测器
    # 如果所有图片的bbox都已缓存，则跳过detector初始化（节省时间）
    # 如果是预裁剪模式，也跳过检测器初始化
    need_detector = False
    if args.use_cropped_3rd:
        print(f"\n✨ 预裁剪模式：跳过检测器初始化 (使用pkl加载BBox)")
        need_detector = False
    elif existing_bbox_map:
        # 检查有多少图片需要新检测
        missing_count = 0
        for pair in paired_images:
            if pair['3rd_path'] not in existing_bbox_map:
                missing_count += 1
        
        if missing_count > 0:
            need_detector = True
            print(f"\n💡 发现 {missing_count} 张图片需要检测bbox，将初始化检测器")
        else:
            print(f"\n✨ 所有图片的bbox均已缓存，跳过检测器初始化（节省时间）")
    else:
        # 没有缓存，需要检测所有图片
        need_detector = True
    
    # 步骤4: 初始化MMDetection检测器（如果需要）
    detector = None
    detector_config = None
    
    if need_detector:
        print("\n" + "=" * 80)
        print("📦 初始化MMDetection检测器")
        print("=" * 80)
        
        detector, detector_config = init_mmdet_detector(args.det_config, args.det_checkpoint, device)
        print("✅ Detector initialized")
    else:
        print("\n" + "=" * 80)
        print("⏭️  跳过检测器初始化")
        print("=" * 80)
    
    # 步骤5: 处理数据（含bbox检测和2D joints GT计算）
    data_list = process_dual_view_data_with_bbox(
        paired_images=paired_images,
        seq_data_dict=seq_data_dict,
        smplx_models=smplx_models,
        detector=detector,
        third_img_dir=args.third_img_dir,
        pov_img_dir=args.pov_img_dir,
        device=device,
        conf_thr=args.conf_thr,
        bbox_ratio=args.bbox_ratio,
        visualize=args.visualize,
        vis_output_dir=args.vis_output_dir if args.visualize else None,
        checkpoint_path=args.checkpoint_path if args.resume else None,
        save_interval=args.save_interval,
        batch_size=args.batch_size,
        detector_config=detector_config,
        existing_bbox_map=existing_bbox_map,  # ⭐ 传入bbox缓存
        yaw_map=yaw_map,  # ⭐ 传入Yaw旋转映射（向后兼容）
        render_params=render_params,  # ⭐⭐ 传入完整渲染参数（Yaw, init_position, camera_hfov）
        use_cropped_3rd=args.use_cropped_3rd,  # ⭐ 传入预裁剪模式标志
        bbox_pkl_dir=args.bbox_pkl_dir,        # ⭐ 传入预裁剪模式bbox目录
        hand_bbox_ratio=args.hand_bbox_ratio,  # ⭐ 传入手部BBox宽放比例
    )
    
    # 步骤6: 保存PKL
    print("\n" + "=" * 80)
    print("💾 保存PKL文件")
    print("=" * 80)
    
    output_data = {'data_list': data_list}
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_pkl), exist_ok=True)
    
    with open(args.output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"✅ Saved to: {args.output_pkl}")
    
    # 清理checkpoint文件（如果使用了resume）
    if args.resume and os.path.exists(args.checkpoint_path):
        try:
            os.remove(args.checkpoint_path)
            print(f"🗑️  Cleaned up checkpoint: {args.checkpoint_path}")
        except Exception as e:
            print(f"⚠️  Failed to remove checkpoint: {e}")
    
    # 统计信息
    print("\n" + "=" * 80)
    print("📊 数据集统计")
    print("=" * 80)
    print(f"   Total frames: {len(data_list)}")
    print(f"   File size: {os.path.getsize(args.output_pkl) / 1024 / 1024:.2f} MB")
    
    # 显示样本
    if len(data_list) > 0:
        sample = data_list[0]
        print(f"\n📋 Sample data item:")
        print(f"   POV image: {sample['pov_img_path']}")
        print(f"   3rd image: {sample['3rd_img_path']}")
        print(f"   Bbox (processed): {sample['bbox_3rd']}")
        print(f"   Bbox (raw): {sample['bbox_3rd_raw']}")
        print(f"   Bbox quality: {sample['bbox_quality']:.3f}")
        print(f"   Mo2Cap2 joints shape: {sample['mo2cap2_local_joints'].shape}")
        print(f"   SMPLX body joints shape: {sample['smplx_body_joints'].shape}")
        print(f"   Left hand local joints shape: {sample['left_hand_local_joints'].shape}")
        print(f"   Right hand local joints shape: {sample['right_hand_local_joints'].shape}")
        print(f"   Wholebody joints shape (deprecated): {sample['wholebody_local_joints'].shape}")
        print(f"   SMPLX params: {list(sample['smplx_params'].keys())}")
    
    print("\n" + "=" * 80)
    print("✅ Done!")
    print("=" * 80)


if __name__ == '__main__':
    main()
