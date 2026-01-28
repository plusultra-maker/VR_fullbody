#!/usr/bin/env python3
"""
直接验证：在实际fisheye图像上验证投影

方法：
1. 读取一个实际的fisheye图像
2. 在图像上手动标记几个清晰可见的关节位置
3. 加载对应的SMPLX参数，计算3D关节位置
4. 使用我们的投影函数计算2D位置
5. 对比手动标记位置和计算位置

这样可以直接验证投影是否正确
"""

import numpy as np
import cv2
import pickle
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def analyze_existing_visualization():
    """
    分析已有的可视化结果，查看偏差模式
    """
    print("=" * 80)
    print("分析已有可视化结果的偏差模式")
    print("=" * 80)
    
    # 读取测试结果PKL
    pkl_path = Path("data/bedlam_dual/annotations/bedlam_dual_rp_cropped_test_200_method_b.pkl")
    
    if not pkl_path.exists():
        print(f"PKL文件不存在: {pkl_path}")
        print("请先运行测试脚本生成数据")
        return
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"\n加载了 {len(data['data_list'])} 个样本")
    
    # 检查几个样本的ego view 2D joints
    print("\n检查ego view 2D joints分布:")
    print("-" * 60)
    
    cx, cy = 512, 512  # 图像中心
    
    for i, sample in enumerate(data['data_list'][:5]):
        if 'joints_2d_ego' not in sample:
            print(f"样本 {i}: 没有 joints_2d_ego")
            continue
        
        joints_2d = sample['joints_2d_ego']
        
        # 计算有效关节的平均半径
        valid_mask = joints_2d[:, 0] >= 0
        if valid_mask.sum() == 0:
            print(f"样本 {i}: 没有有效的2D关节")
            continue
        
        valid_joints = joints_2d[valid_mask]
        r_values = np.sqrt((valid_joints[:, 0] - cx)**2 + (valid_joints[:, 1] - cy)**2)
        
        print(f"\n样本 {i}: {sample.get('pov_img_path', 'unknown')}")
        print(f"  有效关节数: {valid_mask.sum()}/55")
        print(f"  r范围: {r_values.min():.1f} - {r_values.max():.1f} pixels")
        print(f"  平均r: {r_values.mean():.1f} pixels")
        
        # 检查wrist关节（通常比较清晰）
        left_wrist_idx = 20
        right_wrist_idx = 21
        
        lw = joints_2d[left_wrist_idx]
        rw = joints_2d[right_wrist_idx]
        
        if lw[0] >= 0:
            lw_r = np.sqrt((lw[0] - cx)**2 + (lw[1] - cy)**2)
            lw_theta = lw_r / 326 * 180 / np.pi
            print(f"  左腕: ({lw[0]:.1f}, {lw[1]:.1f}), r={lw_r:.1f}, theta={lw_theta:.1f}°")
        
        if rw[0] >= 0:
            rw_r = np.sqrt((rw[0] - cx)**2 + (rw[1] - cy)**2)
            rw_theta = rw_r / 326 * 180 / np.pi
            print(f"  右腕: ({rw[0]:.1f}, {rw[1]:.1f}), r={rw_r:.1f}, theta={rw_theta:.1f}°")


def check_camera_position():
    """
    检查相机位置计算是否正确
    
    根据code_of_cubemap_to_fisheye_image_example.py:
    - 相机位置是Head位置 + 0.20m * Head前方向
    - 但"前方向"在不同坐标系中可能不同
    """
    print("\n" + "=" * 80)
    print("检查相机位置计算")
    print("=" * 80)
    
    print("""
当前实现 (compute_ego_camera_extrinsics):
- 相机位置: head_pos + 0.20 * head_z
- head_z = head_rot[:, :, 2] (Head旋转矩阵的第3列)

问题：Head_Z在SMPLX中是什么方向？
- SMPLX坐标系: X=右, Y=上, Z=前
- Head的局部Z轴应该指向Head前方

但如果Head的局部坐标系定义不同，这里可能有误。

另一个可能的问题：
- 相机偏移0.20m是在世界坐标系还是局部坐标系？
- 如果Head有旋转，这个偏移的方向会改变

验证方法：
1. 打印出几个样本的head_pos, head_rot, cam_pos
2. 检查cam_pos是否在合理位置
""")


def investigate_theta_overestimate():
    """
    调查theta是否被高估（导致r偏大，与用户观察相反）
    或被低估（导致r偏小，向中心偏移）
    """
    print("\n" + "=" * 80)
    print("调查theta计算")
    print("=" * 80)
    
    print("""
用户观察: 计算的点向中心偏移
这意味着: 计算的r < 实际的r
由于: r = f * theta
所以: 计算的theta < 实际的theta

什么情况会导致theta偏小？

theta = arccos(z / |v|)

1. 如果z被高估:
   - z / |v| 偏大
   - arccos(大值) 偏小
   - theta偏小 ✓

2. 如果|v|被低估:
   - z / |v| 偏大
   - theta偏小 ✓

问题可能出在相机坐标系的z分量计算上。

让我们检查一下相机坐标系的定义是否与omnicv一致：

omnicv定义（从源码推断）：
- 使用标准相机坐标系
- Z轴指向前方（光轴方向）
- Y轴指向下方（图像Y轴方向）
- X轴指向右方（图像X轴方向）

我们的定义（compute_ego_camera_extrinsics）:
- Z_cam = -Head_Y (Camera Look is Head Down)
- Y_cam = -Head_Z
- X_cam = -Head_X

这里有一个问题：
如果相机"向下看"（看向身体），那么光轴Z应该指向"下方"。
但omnicv/fisheye的Z轴应该指向"前方"。

这可能存在坐标系不匹配的问题！
""")


def create_test_with_known_position():
    """
    创建一个已知位置的测试case
    """
    print("\n" + "=" * 80)
    print("创建已知位置测试")
    print("=" * 80)
    
    # 假设一个简单的case：
    # - Head朝前（global_orient = 0）
    # - 一个点在正下方，距离Head 0.5m
    
    # 在这种情况下：
    # - Head_Y向上（SMPLX坐标系）
    # - 相机光轴向下（-Head_Y）
    # - 点在正下方
    
    # 相机坐标系中：
    # - 该点应该在Z轴正方向（光轴前方）
    # - X和Y都接近0
    # - theta应该接近0
    # - r应该接近0（在图像中心）
    
    print("""
测试case：
- Head朝前，位于原点
- 相机位于Head前方0.2m（SMPLX坐标系中是+Z方向）
- 目标点在Head正下方0.5m（SMPLX坐标系中是-Y方向）

计算：
1. cam_pos = [0, 0, 0.2] (Head_Z = [0, 0, 1])
2. 目标点 = [0, -0.5, 0]
3. 相机坐标系中的目标点 = R_w2c @ (目标点 - cam_pos)

问题：相机光轴是-Head_Y = [0, -1, 0]
但目标点在[0, -0.5, 0]，即沿着光轴方向！

这意味着在相机坐标系中，这个点应该有较大的正Z值。

让我用代码验证...
""")
    
    # 模拟计算
    import numpy as np
    
    # Head朝前，无旋转（identity rotation matrix）
    head_rot = np.eye(3)
    head_pos = np.array([0.0, 0.0, 0.0])
    
    # 根据compute_ego_camera_extrinsics的定义
    head_z = head_rot[:, 2]  # [0, 0, 1]
    cam_pos = head_pos + 0.20 * head_z  # [0, 0, 0.2]
    
    # 相机坐标系基向量
    cam_z = -head_rot[:, 1]  # [0, -1, 0] - 光轴
    cam_y = -head_rot[:, 2]  # [0, 0, -1] - 图像下方
    cam_x = -head_rot[:, 0]  # [-1, 0, 0] - 图像右方
    
    R_c2w = np.column_stack([cam_x, cam_y, cam_z])
    R_w2c = R_c2w.T
    
    # 目标点：在Head正下方0.5m
    target_world = np.array([0.0, -0.5, 0.0])
    
    # 转换到相机坐标系
    target_cam = R_w2c @ (target_world - cam_pos)
    
    print(f"\n计算结果：")
    print(f"Head位置: {head_pos}")
    print(f"相机位置: {cam_pos}")
    print(f"目标点(世界): {target_world}")
    print(f"目标点(相机): {target_cam}")
    print(f"\n相机坐标系基向量:")
    print(f"X_cam (右): {cam_x}")
    print(f"Y_cam (下): {cam_y}")
    print(f"Z_cam (前): {cam_z}")
    
    # 计算theta
    x, y, z = target_cam
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(z / r_3d)
    theta_deg = np.degrees(theta)
    
    print(f"\ntheta = {theta_deg:.2f}°")
    print(f"r_pixel = f * theta = 326 * {theta:.4f} = {326 * theta:.2f}")
    
    # 期望：如果点在光轴上，theta应该接近0
    # 但实际上...
    if theta_deg > 5:
        print(f"\n⚠️ 异常: theta应该接近0（点在光轴方向），但实际是{theta_deg:.2f}°")
        print("这说明相机坐标系的定义可能有问题！")


if __name__ == "__main__":
    analyze_existing_visualization()
    check_camera_position()
    investigate_theta_overestimate()
    create_test_with_known_position()
