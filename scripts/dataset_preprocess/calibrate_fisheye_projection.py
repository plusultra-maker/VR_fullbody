#!/usr/bin/env python3
"""
分析omnicv投影误差并找到正确的校正因子

关键发现：
- 实际r比理论r(f*theta)大约6-7%
- 误差随角度增大
- 这是系统性误差，可以通过修正f或使用不同模型来校正
"""

import numpy as np
import cv2
from pathlib import Path

try:
    import py360convert
    from omnicv import fisheyeImgConv
    HAS_OMNICV = True
except ImportError:
    HAS_OMNICV = False

# 配置
EQUI_HEIGHT = 1024
EQUI_WIDTH = 2048
FISHEYE_OUT_SHAPE = (1024, 1024)
FISHEYE_F = 326
FISHEYE_W = 1.0
CUBE_SIZE = 512


def find_color_center(img, color, tolerance=30):
    lower = np.array([max(0, c - tolerance) for c in color])
    upper = np.array([min(255, c + tolerance) for c in color])
    mask = cv2.inRange(img, lower, upper)
    coords = np.column_stack(np.where(mask > 0))
    if len(coords) == 0:
        return None
    return (np.mean(coords[:, 1]), np.mean(coords[:, 0]))


def collect_calibration_data():
    """收集校准数据点"""
    if not HAS_OMNICV:
        print("omnicv not installed")
        return None
    
    # 创建测试cubemap
    cube_faces = {}
    for face in ['F', 'B', 'L', 'R', 'U', 'D']:
        cube_faces[face] = np.ones((CUBE_SIZE, CUBE_SIZE, 3), dtype=np.uint8) * 255
    
    # 放置多个测试点
    test_data = []
    color_idx = 0
    
    # 生成足够多的不同颜色
    colors = []
    for r in range(0, 256, 50):
        for g in range(0, 256, 50):
            for b in range(0, 256, 50):
                if r + g + b > 100 and r + g + b < 650:  # 避免太暗或太亮
                    colors.append((b, g, r))
    
    # 在Front面放置测试点（细粒度）
    offsets = list(range(0, 220, 10))
    
    for offset in offsets:
        if color_idx >= len(colors):
            break
        px = CUBE_SIZE//2 + offset
        py = CUBE_SIZE//2
        color = colors[color_idx]
        cv2.circle(cube_faces['F'], (px, py), 5, color, -1)
        
        # 计算理论theta
        nx = offset / (CUBE_SIZE/2)
        theta = np.arctan(nx)
        
        test_data.append({
            'offset': offset,
            'color': color,
            'theta_rad': theta,
            'theta_deg': np.degrees(theta)
        })
        color_idx += 1
    
    # 转换
    equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                 mode='bilinear', cube_format='dict')
    
    mapper = fisheyeImgConv()
    fisheye = mapper.equirect2Fisheye_FOV(
        equi_img,
        outShape=FISHEYE_OUT_SHAPE,
        f=FISHEYE_F,
        w_=FISHEYE_W,
        angles=(0, 0, 225)
    )
    
    # 收集实际位置
    cx, cy = 512, 512
    results = []
    
    for td in test_data:
        pos = find_color_center(fisheye, td['color'])
        if pos:
            r_actual = np.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
            r_theory = FISHEYE_F * td['theta_rad']
            
            results.append({
                'theta_rad': td['theta_rad'],
                'theta_deg': td['theta_deg'],
                'r_theory': r_theory,
                'r_actual': r_actual
            })
    
    return results


def analyze_and_fit():
    """分析误差并拟合校正模型"""
    print("=" * 80)
    print("分析omnicv投影误差并拟合校正模型")
    print("=" * 80)
    
    results = collect_calibration_data()
    if not results:
        return
    
    print(f"\n收集了 {len(results)} 个数据点")
    
    # 提取数据
    theta_rad = np.array([r['theta_rad'] for r in results])
    theta_deg = np.array([r['theta_deg'] for r in results])
    r_theory = np.array([r['r_theory'] for r in results])
    r_actual = np.array([r['r_actual'] for r in results])
    
    # 计算误差
    error = r_actual - r_theory
    rel_error = error / np.maximum(r_theory, 1e-6) * 100
    
    print("\n数据点（θ>5°）:")
    print("-" * 70)
    print(f"{'θ(deg)':<10} {'r_theory':<12} {'r_actual':<12} {'误差':<12} {'相对误差':<12}")
    print("-" * 70)
    for i, r in enumerate(results):
        if r['theta_deg'] > 5:
            print(f"{r['theta_deg']:<10.2f} {r['r_theory']:<12.2f} {r['r_actual']:<12.2f} "
                  f"{r['r_actual']-r['r_theory']:+.2f}        {rel_error[i]:+.1f}%")
    
    # 方法1: 简单线性缩放 r_actual = k * r_theory
    mask = r_theory > 10  # 排除中心点
    k = np.mean(r_actual[mask] / r_theory[mask])
    print(f"\n方法1 - 线性缩放: r_actual ≈ {k:.4f} × r_theory")
    print(f"  等效焦距: f_effective = {FISHEYE_F * k:.2f} (原f={FISHEYE_F})")
    
    # 方法2: 拟合 r = f' * theta
    # 即找 f' 使得 r_actual = f' * theta
    f_fitted = np.mean(r_actual[mask] / theta_rad[mask])
    print(f"\n方法2 - 直接拟合焦距: f_fitted = {f_fitted:.2f}")
    
    # 验证两种方法
    print("\n验证校正效果:")
    print("-" * 70)
    print(f"{'θ(deg)':<10} {'原误差':<12} {'方法1校正后':<15} {'方法2校正后':<15}")
    print("-" * 70)
    
    for i, r in enumerate(results):
        if r['theta_deg'] > 5 and r['theta_deg'] < 40:
            orig_error = r['r_actual'] - r['r_theory']
            corrected1 = r['r_actual'] - k * r['r_theory']
            corrected2 = r['r_actual'] - f_fitted * r['theta_rad']
            print(f"{r['theta_deg']:<10.2f} {orig_error:+.2f}px       {corrected1:+.2f}px          {corrected2:+.2f}px")
    
    # 计算校正后的RMSE
    r_pred1 = k * r_theory
    r_pred2 = f_fitted * theta_rad
    
    rmse_orig = np.sqrt(np.mean((r_actual - r_theory)**2))
    rmse1 = np.sqrt(np.mean((r_actual[mask] - r_pred1[mask])**2))
    rmse2 = np.sqrt(np.mean((r_actual[mask] - r_pred2[mask])**2))
    
    print(f"\n校正效果:")
    print(f"  原始RMSE: {rmse_orig:.3f} px")
    print(f"  方法1 RMSE: {rmse1:.3f} px")
    print(f"  方法2 RMSE: {rmse2:.3f} px")
    
    # 推荐
    print("\n" + "=" * 80)
    print("结论与建议")
    print("=" * 80)
    print(f"""
发现：
- omnicv的FOV模型(w=1.0)产生的图像，其径向距离比标准Equidistant模型大约{(k-1)*100:.1f}%
- 误差随角度增大，在θ=38°时约为+13px

原因分析：
- 这可能是由于equirectangular到fisheye转换时的插值误差
- 或者omnicv内部使用的公式与标准Equidistant略有不同

建议修正方案：
- 在 project_fisheye_ego 函数中使用校正后的焦距
- 原始 f = {FISHEYE_F}
- 建议 f = {f_fitted:.1f} (校正后)

或者等效地：
- 将计算出的 r 乘以 {k:.4f} 进行校正
""")
    
    return k, f_fitted


def verify_correction():
    """验证校正效果"""
    if not HAS_OMNICV:
        return
    
    print("\n" + "=" * 80)
    print("验证校正效果")
    print("=" * 80)
    
    # 收集数据
    k, f_fitted = 1.069, 348.6  # 使用之前计算的值（如果有）
    
    results = collect_calibration_data()
    if not results:
        return
    
    # 重新计算k和f_fitted
    theta_rad = np.array([r['theta_rad'] for r in results])
    r_theory = np.array([r['r_theory'] for r in results])
    r_actual = np.array([r['r_actual'] for r in results])
    
    mask = r_theory > 10
    k = np.mean(r_actual[mask] / r_theory[mask])
    f_fitted = np.mean(r_actual[mask] / theta_rad[mask])
    
    print(f"\n使用校正参数: k={k:.4f}, f_fitted={f_fitted:.2f}")
    
    # 计算校正后的误差
    print("\n校正前后对比:")
    print("-" * 80)
    
    max_error_before = 0
    max_error_after = 0
    
    for r in results:
        if r['theta_deg'] > 5:
            err_before = abs(r['r_actual'] - r['r_theory'])
            err_after = abs(r['r_actual'] - f_fitted * r['theta_rad'])
            max_error_before = max(max_error_before, err_before)
            max_error_after = max(max_error_after, err_after)
    
    print(f"  校正前最大误差: {max_error_before:.2f} px")
    print(f"  校正后最大误差: {max_error_after:.2f} px")
    print(f"  改善: {(1 - max_error_after/max_error_before)*100:.1f}%")


if __name__ == "__main__":
    result = analyze_and_fit()
    if result:
        verify_correction()
