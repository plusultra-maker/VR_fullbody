#!/usr/bin/env python3
"""
深入分析omnicv FOV模型，找出正确的正向投影公式

关键观察：
- omnicv的逆映射(2D→3D)使用的是FOV畸变模型
- 正向投影(3D→2D)需要求解FOV模型的逆函数

FOV模型的特点：
- rd*w 与 实际theta 不完全相等
- 需要找到 rd 与 theta 的精确关系
"""

import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# omnicv FOV模型参数
F = 326  # 焦距
W = 1.0  # FOV参数
IMG_SIZE = 1024
CX = IMG_SIZE / 2.0
CY = IMG_SIZE / 2.0

def omnicv_rd_to_theta(rd, w=1.0):
    """
    omnicv FOV模型：从归一化半径rd到3D角度theta
    
    从源代码：
    Ps_x = mx * sin(rd*w) / (2*rd*tan(w/2))
    Ps_y = my * sin(rd*w) / (2*rd*tan(w/2))  
    Ps_z = cos(rd*w)
    
    设 mx = rd*cos(phi), my = rd*sin(phi)
    
    则：
    Ps_x = rd*cos(phi) * sin(rd*w) / (2*rd*tan(w/2)) = cos(phi) * sin(rd*w) / (2*tan(w/2))
    Ps_y = sin(phi) * sin(rd*w) / (2*tan(w/2))
    Ps_z = cos(rd*w)
    
    归一化后：
    |Ps|² = sin²(rd*w)/(4*tan²(w/2)) + cos²(rd*w)
    
    theta = arctan2(sqrt(Ps_x² + Ps_y²), Ps_z)
          = arctan2(sin(rd*w)/(2*tan(w/2)), cos(rd*w))
    """
    if np.abs(rd) < 1e-10:
        return 0.0
    
    sin_rdw = np.sin(rd * w)
    cos_rdw = np.cos(rd * w)
    tan_w2 = np.tan(w / 2)
    
    # 在XZ平面上的投影（phi=0）
    Ps_x = sin_rdw / (2 * tan_w2)  # 已经约掉了rd
    Ps_z = cos_rdw
    
    # 归一化因子
    norm = np.sqrt(Ps_x**2 + Ps_z**2)
    
    # 实际的theta
    theta = np.arctan2(Ps_x / norm, Ps_z / norm)
    
    return theta

def theta_to_rd_numerical(theta, w=1.0, max_rd=2.0):
    """
    数值求解：给定theta，求rd
    
    这是FOV模型逆函数的数值解
    """
    if np.abs(theta) < 1e-10:
        return 0.0
    
    # 定义要求解的方程
    def equation(rd):
        return omnicv_rd_to_theta(rd, w) - theta
    
    # 使用Brent方法求根
    try:
        rd = brentq(equation, 0, max_rd)
        return rd
    except:
        return theta / w  # 回退到线性近似

def analyze_fov_nonlinearity():
    """分析FOV模型的非线性特性"""
    print("=" * 70)
    print("分析 FOV 模型的非线性特性")
    print("=" * 70)
    print()
    
    print("rd*w 与 实际theta 的关系：")
    print("-" * 70)
    print(f"{'rd':<10} {'rd*w (°)':<12} {'theta实际 (°)':<14} {'差异 (°)':<12} {'比值':<10}")
    print("-" * 70)
    
    rds = np.linspace(0.1, 1.6, 16)
    
    rd_list = []
    theta_list = []
    
    for rd in rds:
        theta = omnicv_rd_to_theta(rd, W)
        rdw_deg = np.degrees(rd * W)
        theta_deg = np.degrees(theta)
        diff = theta_deg - rdw_deg
        ratio = theta / (rd * W) if rd > 0.01 else 1.0
        
        rd_list.append(rd)
        theta_list.append(theta)
        
        print(f"{rd:<10.4f} {rdw_deg:<12.2f} {theta_deg:<14.2f} {diff:<12.2f} {ratio:<10.4f}")
    
    print()
    print("=" * 70)
    print("推导正向投影公式")
    print("=" * 70)
    print()
    print("给定3D点的theta，需要找到对应的rd：")
    print()
    
    test_thetas = [10, 20, 30, 45, 60, 75, 85]
    
    print("验证数值求解：")
    print("-" * 70)
    print(f"{'theta输入 (°)':<14} {'rd解':<12} {'r=f*rd':<12} {'theta验证 (°)':<14} {'误差 (°)':<10}")
    print("-" * 70)
    
    for theta_deg in test_thetas:
        theta = np.radians(theta_deg)
        rd = theta_to_rd_numerical(theta, W)
        r = F * rd
        
        # 验证
        theta_check = omnicv_rd_to_theta(rd, W)
        error = np.degrees(abs(theta_check - theta))
        
        print(f"{theta_deg:<14.1f} {rd:<12.4f} {r:<12.2f} {np.degrees(theta_check):<14.2f} {error:<10.6f}")
    
    print()
    print("=" * 70)
    print("对比：Equidistant vs FOV")
    print("=" * 70)
    print()
    
    print(f"{'theta (°)':<12} {'r_Equidist':<14} {'r_FOV':<14} {'差异 (%)':<12}")
    print("-" * 50)
    
    for theta_deg in test_thetas:
        theta = np.radians(theta_deg)
        
        # Equidistant: r = f * theta
        r_equidist = F * theta
        
        # FOV: r = f * rd, where rd = solve(theta)
        rd = theta_to_rd_numerical(theta, W)
        r_fov = F * rd
        
        diff_percent = (r_fov - r_equidist) / r_equidist * 100
        
        print(f"{theta_deg:<12.1f} {r_equidist:<14.2f} {r_fov:<14.2f} {diff_percent:<12.2f}")
    
    # 绘图
    plt.figure(figsize=(12, 5))
    
    # 子图1：rd vs theta
    plt.subplot(1, 2, 1)
    theta_range = np.linspace(0.01, 1.5, 100)  # 0-85度
    rd_equidist = theta_range
    rd_fov = [theta_to_rd_numerical(t, W) for t in theta_range]
    
    plt.plot(np.degrees(theta_range), np.degrees(theta_range), 'b-', label='Equidistant: rd = theta')
    plt.plot(np.degrees(theta_range), [r for r in rd_fov], 'r-', label='FOV: rd = f(theta)')
    plt.xlabel('theta (degrees)')
    plt.ylabel('rd (radians)')
    plt.legend()
    plt.title('rd vs theta')
    plt.grid(True)
    
    # 子图2：r vs theta
    plt.subplot(1, 2, 2)
    r_equidist = F * theta_range
    r_fov = [F * rd for rd in rd_fov]
    
    plt.plot(np.degrees(theta_range), r_equidist, 'b-', label='Equidistant: r = f*theta')
    plt.plot(np.degrees(theta_range), r_fov, 'r-', label='FOV: r = f*rd')
    plt.xlabel('theta (degrees)')
    plt.ylabel('r (pixels)')
    plt.legend()
    plt.title('Pixel radius vs theta')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('/home/boyang_intern/VR_fullbody/data/bedlam_dual/fisheye_verification/fov_vs_equidistant.png', dpi=150)
    print()
    print("图表已保存到: data/bedlam_dual/fisheye_verification/fov_vs_equidistant.png")

def derive_closed_form():
    """尝试推导封闭形式的解"""
    print()
    print("=" * 70)
    print("推导封闭形式解（w=1.0的情况）")
    print("=" * 70)
    print()
    print("从FOV模型的定义：")
    print("  Ps_x = sin(rd) / (2*tan(0.5))   (取phi=0)")
    print("  Ps_z = cos(rd)")
    print()
    print("归一化后：")
    print("  |Ps|² = sin²(rd)/(4*tan²(0.5)) + cos²(rd)")
    print("        = sin²(rd)/1.1913 + cos²(rd)")
    print("        = sin²(rd)*0.8394 + cos²(rd)")
    print()
    print("令 k = 1/(4*tan²(0.5)) = 0.8394")
    print("  |Ps|² = k*sin²(rd) + cos²(rd)")
    print("        = k*sin²(rd) + 1 - sin²(rd)")
    print("        = 1 + (k-1)*sin²(rd)")
    print("        = 1 - 0.1606*sin²(rd)")
    print()
    print("归一化后的Ps_z：")
    print("  Ps_z_norm = cos(rd) / sqrt(1 - 0.1606*sin²(rd))")
    print()
    print("所以：")
    print("  theta = arccos(Ps_z_norm)")
    print("        = arccos(cos(rd) / sqrt(1 - 0.1606*sin²(rd)))")
    print()
    print("这是一个复杂的非线性关系，需要数值求解逆函数")
    print()
    
    # 验证公式
    print("验证这个公式：")
    print("-" * 50)
    k = 1 / (4 * np.tan(0.5)**2)
    print(f"k = {k:.6f}")
    print()
    
    for rd in [0.2, 0.5, 0.8, 1.0, 1.2]:
        # 使用公式
        sin_rd = np.sin(rd)
        cos_rd = np.cos(rd)
        norm_sq = 1 + (k-1) * sin_rd**2
        Ps_z_norm = cos_rd / np.sqrt(norm_sq)
        theta_formula = np.arccos(Ps_z_norm)
        
        # 使用完整函数
        theta_full = omnicv_rd_to_theta(rd, 1.0)
        
        print(f"rd={rd:.2f}: formula theta={np.degrees(theta_formula):.4f}°, "
              f"full theta={np.degrees(theta_full):.4f}°")

def create_lookup_table():
    """创建查找表用于快速投影"""
    print()
    print("=" * 70)
    print("创建投影查找表")
    print("=" * 70)
    print()
    
    # 生成高精度查找表
    n_points = 1000
    theta_max = np.pi / 2  # 90度（半球）
    
    theta_table = np.linspace(0, theta_max, n_points)
    rd_table = np.array([theta_to_rd_numerical(t, W) for t in theta_table])
    
    print(f"查找表：{n_points} 个点，theta范围 [0, 90]°")
    print()
    
    # 可以用线性插值
    print("示例使用（线性插值）：")
    test_thetas = [15, 30, 45, 60, 75]
    
    for theta_deg in test_thetas:
        theta = np.radians(theta_deg)
        rd = np.interp(theta, theta_table, rd_table)
        r = F * rd
        print(f"theta={theta_deg}° -> rd={rd:.6f} -> r={r:.2f}px")
    
    # 保存查找表
    np.savez('/home/boyang_intern/VR_fullbody/data/bedlam_dual/fisheye_verification/fov_lookup_table.npz',
             theta=theta_table, rd=rd_table)
    print()
    print("查找表已保存到: data/bedlam_dual/fisheye_verification/fov_lookup_table.npz")

if __name__ == '__main__':
    analyze_fov_nonlinearity()
    derive_closed_form()
    create_lookup_table()
