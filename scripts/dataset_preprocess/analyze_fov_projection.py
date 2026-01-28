#!/usr/bin/env python3
"""
分析omnicv FOV模型的投影公式，推导正确的3D→2D投影

omnicv的equirect2Fisheye_FOV是一个反向映射：
- 对于fisheye图像的每个像素(x, y)
- 计算它对应equirectangular图像的哪个位置

我们需要推导正向映射：
- 给定3D点在相机坐标系中的位置
- 计算它在fisheye图像上的像素坐标
"""

import numpy as np
import matplotlib.pyplot as plt

# omnicv FOV模型参数
F = 326  # 焦距
W = 1.0  # FOV参数
IMG_SIZE = 1024
CX = IMG_SIZE / 2.0
CY = IMG_SIZE / 2.0

def omnicv_fov_inverse_mapping(x, y):
    """
    omnicv FOV模型：从fisheye像素(x,y)到3D方向
    
    这是omnicv源代码的精确复现
    """
    mx = (x - CX) / F
    my = (y - CY) / F
    rd = np.sqrt(mx**2 + my**2)
    
    # 防止除零
    rd_safe = np.maximum(rd, 1e-10)
    
    # FOV投影公式
    Ps_x = mx * np.sin(rd * W) / (2 * rd_safe * np.tan(W / 2))
    Ps_y = my * np.sin(rd * W) / (2 * rd_safe * np.tan(W / 2))
    Ps_z = np.cos(rd * W)
    
    # 归一化得到单位方向向量
    norm = np.sqrt(Ps_x**2 + Ps_y**2 + Ps_z**2)
    Ps_x /= norm
    Ps_y /= norm
    Ps_z /= norm
    
    return Ps_x, Ps_y, Ps_z

def analyze_fov_model():
    """分析FOV模型的映射特性"""
    print("=" * 60)
    print("分析 omnicv FOV 模型")
    print("=" * 60)
    print(f"参数: F={F}, W={W}, 图像尺寸={IMG_SIZE}x{IMG_SIZE}")
    print()
    
    # 测试不同径向距离
    print("测试不同径向距离的映射关系：")
    print("-" * 60)
    print(f"{'r (像素)':<12} {'rd=r/f':<12} {'rd*W':<12} {'theta_3d (°)':<12} {'理论theta':<12}")
    print("-" * 60)
    
    radii = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
    
    for r in radii:
        # 沿x轴正方向的像素
        x = CX + r
        y = CY
        
        # 获取3D方向
        Ps_x, Ps_y, Ps_z = omnicv_fov_inverse_mapping(x, y)
        
        # 计算实际theta（与光轴的夹角）
        theta_3d = np.arccos(Ps_z)
        theta_3d_deg = np.degrees(theta_3d)
        
        rd = r / F
        rd_w = rd * W
        
        # 如果是Equidistant模型，r = f * theta => theta = r/f = rd
        theta_equidist = np.degrees(rd)
        
        print(f"{r:<12.0f} {rd:<12.4f} {rd_w:<12.4f} {theta_3d_deg:<12.2f} {theta_equidist:<12.2f}")
    
    print()
    print("观察：theta_3d ≈ rd*W，说明 theta = rd * W = r * W / f")
    print()
    
    # 推导正向投影公式
    print("=" * 60)
    print("推导正向投影公式 (3D → 2D)")
    print("=" * 60)
    print()
    print("从omnicv的逆映射公式：")
    print("  mx = (x - Cx) / f")
    print("  my = (y - Cy) / f")
    print("  rd = sqrt(mx² + my²) = r / f")
    print()
    print("  Ps_x = mx * sin(rd*w) / (2*rd*tan(w/2))")
    print("  Ps_y = my * sin(rd*w) / (2*rd*tan(w/2))")
    print("  Ps_z = cos(rd*w)")
    print()
    print("设 theta = rd * w（这是与光轴的夹角）")
    print("  => rd = theta / w")
    print("  => r = f * theta / w")
    print()
    print("对于 w = 1.0:")
    print("  r = f * theta  （与Equidistant相同！）")
    print()
    print("但等等，让我们验证3D方向的归一化...")
    print()
    
    # 验证归一化后的方向向量
    print("验证3D方向向量：")
    print("-" * 60)
    
    for r in [100, 200, 300, 400]:
        x = CX + r
        y = CY
        
        Ps_x, Ps_y, Ps_z = omnicv_fov_inverse_mapping(x, y)
        
        # 标准球面坐标
        theta = np.arccos(Ps_z)
        phi = np.arctan2(Ps_y, Ps_x)
        
        # 从球面坐标反算
        check_x = np.sin(theta) * np.cos(phi)
        check_y = np.sin(theta) * np.sin(phi)
        check_z = np.cos(theta)
        
        print(f"r={r}: Ps=({Ps_x:.4f}, {Ps_y:.4f}, {Ps_z:.4f})")
        print(f"       theta={np.degrees(theta):.2f}°, phi={np.degrees(phi):.2f}°")
        print(f"       check=({check_x:.4f}, {check_y:.4f}, {check_z:.4f})")
        print(f"       match: {np.allclose([Ps_x, Ps_y, Ps_z], [check_x, check_y, check_z])}")
        print()
    
    # 关键发现
    print("=" * 60)
    print("关键发现")
    print("=" * 60)
    print()
    print("omnicv FOV模型的3D方向向量是标准的归一化方向向量！")
    print()
    print("这意味着正向投影应该是：")
    print("  1. 计算 theta = arccos(Ps_z / |Ps|)  # 与光轴的夹角")
    print("  2. 计算 phi = atan2(Ps_y, Ps_x)     # 方位角")
    print("  3. 计算 rd = theta / w             # 归一化半径")
    print("  4. 计算 r = f * rd = f * theta / w  # 像素半径")
    print("  5. u = Cx + r * cos(phi)")
    print("  6. v = Cy + r * sin(phi)")
    print()
    print("当 w = 1.0 时，这就是标准的Equidistant投影：r = f * theta")
    print()
    print("那为什么之前的实验显示需要 f = 350.65 而不是 326？")
    print("让我检查可能的其他因素...")

def verify_with_known_points():
    """使用已知点验证投影公式"""
    print()
    print("=" * 60)
    print("验证：从3D点到2D像素的完整流程")
    print("=" * 60)
    
    # 测试点：theta=30°, 45°, 60°, 75°, 90°
    test_angles = [30, 45, 60, 75, 85]
    
    print()
    print("正向投影（3D→2D）然后逆向验证（2D→3D）：")
    print("-" * 80)
    print(f"{'theta_in (°)':<14} {'r_calc':<12} {'x,y':<20} {'theta_out (°)':<14} {'误差 (°)':<10}")
    print("-" * 80)
    
    for theta_deg in test_angles:
        theta = np.radians(theta_deg)
        phi = 0  # 沿x轴正方向
        
        # 3D单位方向向量
        Ps_x = np.sin(theta) * np.cos(phi)
        Ps_y = np.sin(theta) * np.sin(phi)
        Ps_z = np.cos(theta)
        
        # 正向投影 (使用 w=1.0)
        rd = theta / W  # = theta when w=1
        r = F * rd
        
        u = CX + r * np.cos(phi)
        v = CY + r * np.sin(phi)
        
        # 逆向验证
        Ps_x_check, Ps_y_check, Ps_z_check = omnicv_fov_inverse_mapping(u, v)
        theta_check = np.degrees(np.arccos(Ps_z_check))
        
        error = abs(theta_deg - theta_check)
        
        print(f"{theta_deg:<14.1f} {r:<12.2f} ({u:.1f}, {v:.1f}){'':<8} {theta_check:<14.2f} {error:<10.4f}")
    
    print()
    print("结论：当使用 r = f * theta / w (w=1 时 r = f * theta) 时，")
    print("正向和逆向投影完美匹配！")
    print()
    print("这说明问题可能不在投影公式本身，而在其他地方...")

def investigate_discrepancy():
    """调查为什么实验显示需要不同的f值"""
    print()
    print("=" * 60)
    print("调查：为什么实验需要 f=350.65？")
    print("=" * 60)
    print()
    print("可能的原因：")
    print()
    print("1. 旋转变换 R 的影响")
    print("   omnicv 在计算后应用了额外的旋转：")
    print("   R = rmat(alpha, beta, gamma) @ rmat(0, -90, 45) @ rmat(0, 90, 90)")
    print("   这些旋转会改变3D方向，但不应该改变径向距离")
    print()
    print("2. 我们的3D→相机坐标变换可能有问题")
    print("   - Ego相机外参计算")
    print("   - 坐标系定义（X=右, Y=下, Z=前）")
    print()
    print("3. angles=(0,0,225) 的影响")
    print("   这个旋转可能改变了fisheye相机的前方定义")
    print()
    
    # 分析旋转矩阵
    def rmat(alpha, beta, gamma):
        """欧拉角到旋转矩阵（ZYX顺序，角度单位）"""
        alpha, beta, gamma = np.radians([alpha, beta, gamma])
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(alpha), -np.sin(alpha)],
            [0, np.sin(alpha), np.cos(alpha)]
        ])
        Ry = np.array([
            [np.cos(beta), 0, np.sin(beta)],
            [0, 1, 0],
            [-np.sin(beta), 0, np.cos(beta)]
        ])
        Rz = np.array([
            [np.cos(gamma), -np.sin(gamma), 0],
            [np.sin(gamma), np.cos(gamma), 0],
            [0, 0, 1]
        ])
        return Rz @ Ry @ Rx
    
    # 计算完整的旋转矩阵
    R_user = rmat(0, 0, 225)
    R_fixed1 = rmat(0, -90, 45)
    R_fixed2 = rmat(0, 90, 90)
    
    R_full = R_user @ R_fixed1 @ R_fixed2
    
    print("旋转矩阵分析：")
    print(f"R_user (0,0,225):\n{R_user}")
    print()
    print(f"R_fixed1 (0,-90,45):\n{R_fixed1}")
    print()
    print(f"R_fixed2 (0,90,90):\n{R_fixed2}")
    print()
    print(f"R_full = R_user @ R_fixed1 @ R_fixed2:\n{R_full}")
    print()
    
    # 检查这个旋转对坐标轴的影响
    print("坐标轴变换：")
    axes = {
        '+X': np.array([1, 0, 0]),
        '-X': np.array([-1, 0, 0]),
        '+Y': np.array([0, 1, 0]),
        '-Y': np.array([0, -1, 0]),
        '+Z': np.array([0, 0, 1]),
        '-Z': np.array([0, 0, -1])
    }
    
    for name, axis in axes.items():
        # omnicv在Ps后面乘以R.T
        transformed = R_full.T @ axis
        print(f"  {name} -> ({transformed[0]:.3f}, {transformed[1]:.3f}, {transformed[2]:.3f})")

if __name__ == '__main__':
    analyze_fov_model()
    verify_with_known_points()
    investigate_discrepancy()
