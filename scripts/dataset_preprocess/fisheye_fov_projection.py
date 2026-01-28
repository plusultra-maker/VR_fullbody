#!/usr/bin/env python3
"""
正确的omnicv FOV模型投影函数

omnicv的FOV模型（w=1.0）的投影规则：
1. 从3D方向计算theta（与光轴的夹角）
2. 使用FOV模型的逆函数求rd = f^{-1}(theta)
3. r = f * rd

FOV模型的正向映射（rd -> theta）：
  theta = arccos(cos(rd) / sqrt(1 - 0.1606*sin²(rd)))
  
需要求解逆函数得到 rd = f^{-1}(theta)
"""

import numpy as np
from scipy.optimize import brentq

# FOV模型参数
FOV_F = 326.0
FOV_W = 1.0
FOV_K = 1.0 / (4 * np.tan(FOV_W / 2)**2)  # ≈ 0.8377

# 预计算查找表以加速
_LOOKUP_THETA = None
_LOOKUP_RD = None

def _init_lookup_table(n_points=1000):
    """初始化查找表"""
    global _LOOKUP_THETA, _LOOKUP_RD
    
    theta_max = np.pi / 2  # 90度
    rd_max = 1.6  # 对应约92度
    
    # 从rd计算theta
    rd_table = np.linspace(0, rd_max, n_points)
    theta_table = np.zeros_like(rd_table)
    
    for i, rd in enumerate(rd_table):
        if rd < 1e-10:
            theta_table[i] = 0.0
        else:
            sin_rd = np.sin(rd)
            cos_rd = np.cos(rd)
            norm_sq = 1 + (FOV_K - 1) * sin_rd**2
            Ps_z_norm = cos_rd / np.sqrt(norm_sq)
            theta_table[i] = np.arccos(np.clip(Ps_z_norm, -1, 1))
    
    _LOOKUP_THETA = theta_table
    _LOOKUP_RD = rd_table

def _theta_to_rd_lookup(theta):
    """使用查找表从theta获取rd"""
    global _LOOKUP_THETA, _LOOKUP_RD
    
    if _LOOKUP_THETA is None:
        _init_lookup_table()
    
    # 使用线性插值
    return np.interp(theta, _LOOKUP_THETA, _LOOKUP_RD)

def _rd_to_theta(rd):
    """FOV模型：从rd计算theta"""
    if np.abs(rd) < 1e-10:
        return 0.0
    
    sin_rd = np.sin(rd)
    cos_rd = np.cos(rd)
    norm_sq = 1 + (FOV_K - 1) * sin_rd**2
    Ps_z_norm = cos_rd / np.sqrt(norm_sq)
    theta = np.arccos(np.clip(Ps_z_norm, -1, 1))
    return theta

def _theta_to_rd_numerical(theta):
    """数值求解：给定theta，求rd"""
    if np.abs(theta) < 1e-10:
        return 0.0
    
    try:
        rd = brentq(lambda rd: _rd_to_theta(rd) - theta, 0, 2.0)
        return rd
    except:
        return theta  # 回退

def project_fisheye_fov(joints_cam, img_w=1024, img_h=1024, f=326.0, w=1.0, use_lookup=True):
    """
    使用omnicv FOV模型的fisheye投影
    
    与Equidistant投影的区别：
    - Equidistant: r = f * theta
    - FOV: r = f * rd, where rd = f^{-1}(theta)
    
    Args:
        joints_cam: (N, 3) 相机坐标系下的关节位置
                    X = Right, Y = Down, Z = Forward
        img_w, img_h: 图像尺寸
        f: 焦距（默认326.0，与omnicv一致）
        w: FOV参数（默认1.0，与omnicv一致）
        use_lookup: 是否使用查找表加速（True）
    
    Returns:
        pixels: (N, 2) 像素坐标，无效点为[-1, -1]
    """
    x = joints_cam[:, 0]
    y = joints_cam[:, 1]
    z = joints_cam[:, 2]
    
    # 计算距离
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    safe_r = np.maximum(r_3d, 1e-10)
    
    # theta: 与光轴(Z)的夹角
    cos_theta = z / safe_r
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    
    # phi: 方位角
    phi = np.arctan2(y, x)
    
    # 使用FOV模型计算rd
    if use_lookup:
        rd = np.array([_theta_to_rd_lookup(t) for t in theta])
    else:
        rd = np.array([_theta_to_rd_numerical(t) for t in theta])
    
    # r = f * rd
    r_2d = f * rd
    
    # 转换到像素坐标
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 可见性检查
    # z > 0 (在前方) 且 theta <= 90度 (FOV 180)
    is_valid = (z > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels

def project_fisheye_fov_vectorized(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """
    向量化版本的FOV投影（更快）
    
    使用预计算的查找表进行批量插值
    """
    global _LOOKUP_THETA, _LOOKUP_RD
    
    if _LOOKUP_THETA is None:
        _init_lookup_table()
    
    x = joints_cam[:, 0]
    y = joints_cam[:, 1]
    z = joints_cam[:, 2]
    
    # 计算距离
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    safe_r = np.maximum(r_3d, 1e-10)
    
    # theta: 与光轴(Z)的夹角
    cos_theta = z / safe_r
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    
    # phi: 方位角
    phi = np.arctan2(y, x)
    
    # 使用查找表批量插值
    rd = np.interp(theta, _LOOKUP_THETA, _LOOKUP_RD)
    
    # r = f * rd
    r_2d = f * rd
    
    # 转换到像素坐标
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    # 可见性检查
    is_valid = (z > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels


# ============================================================
# 测试和验证
# ============================================================

def test_fov_projection():
    """测试FOV投影的正确性"""
    print("=" * 60)
    print("测试 FOV 投影函数")
    print("=" * 60)
    
    # 初始化查找表
    _init_lookup_table()
    
    # 测试不同角度
    test_angles = [10, 20, 30, 45, 60, 75, 85]
    
    print()
    print("对比 Equidistant vs FOV 投影：")
    print("-" * 60)
    print(f"{'theta (°)':<12} {'r_Equidist':<14} {'r_FOV':<14} {'差异 (px)':<12}")
    print("-" * 60)
    
    for theta_deg in test_angles:
        theta = np.radians(theta_deg)
        phi = 0  # 沿X轴正方向
        
        # 创建3D点
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        
        joints = np.array([[x, y, z]])
        
        # Equidistant投影 (r = f * theta)
        r_equidist = 326.0 * theta
        u_equidist = 512 + r_equidist * np.cos(phi)
        
        # FOV投影
        pixels_fov = project_fisheye_fov_vectorized(joints)
        u_fov = pixels_fov[0, 0]
        r_fov = u_fov - 512
        
        diff = r_fov - r_equidist
        
        print(f"{theta_deg:<12.1f} {r_equidist:<14.2f} {r_fov:<14.2f} {diff:<12.2f}")
    
    print()
    print("验证完成！FOV投影在小角度时半径更大，大角度时接近Equidistant。")

if __name__ == '__main__':
    test_fov_projection()
