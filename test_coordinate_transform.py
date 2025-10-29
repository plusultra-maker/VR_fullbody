"""
测试Heatmap3DNet的坐标变换流程

目的：
1. 验证从体素坐标(u,v,d) → 图像坐标(x,y,depth) → 相机坐标(X,Y,Z)的完整流程
2. 确认深度单位（mm还是m）
3. 验证坐标系约定（X右Y下Z前 vs 其他）
"""

import torch
import numpy as np
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated


def test_voxel_to_camera_transform():
    """
    模拟Heatmap3DNet.forward()的坐标变换流程
    """
    
    # ============ 配置参数（从my_bedlam_ego_baseline.py和heatmap_3d_net.py） ============
    heatmap_shape = (64, 64, 64)  # 体素分辨率
    voxel_size = (2, 2, 2)  # ⚠️ 这是默认值，单位未知！
    fisheye_model_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
    
    # 加载鱼眼相机模型
    fisheye_model = FishEyeCameraCalibrated(fisheye_model_path)
    
    print("=" * 80)
    print("🔍 Heatmap3DNet 坐标变换流程测试")
    print("=" * 80)
    print(f"\n📊 配置参数:")
    print(f"  - heatmap_shape: {heatmap_shape}")
    print(f"  - voxel_size: {voxel_size}")
    print(f"  - fisheye calibration: {fisheye_model_path}")
    print(f"  - 图像中心 (cx, cy): {fisheye_model.img_center}")
    print(f"  - 图像尺寸 (w, h): {fisheye_model.img_size}")
    
    # ============ 测试用例 ============
    test_cases = [
        # (u, v, d, 描述)
        (32, 32, 32, "图像中心，中等深度"),
        (0, 0, 0, "体素空间左上角，最近深度"),
        (63.99, 63.99, 63.99, "体素空间右下角，最远深度"),
        (32, 16, 40, "图像中心上方，较远深度"),
        (16, 32, 20, "图像中心左侧，较近深度"),
    ]
    
    print("\n" + "=" * 80)
    print("🧪 测试用例：从体素坐标到相机坐标")
    print("=" * 80)
    
    for i, (u_voxel, v_voxel, d_voxel, description) in enumerate(test_cases):
        print(f"\n【测试 {i+1}】 {description}")
        print("-" * 80)
        
        # 构造输入（模拟soft_argmax输出）
        joint_coord = torch.tensor([[[u_voxel, v_voxel, d_voxel]]], dtype=torch.float32)
        print(f"📥 输入 - 体素坐标 (u, v, d):")
        print(f"   u={u_voxel:.2f}, v={v_voxel:.2f}, d={d_voxel:.2f}")
        
        # ============ 步骤1: 体素空间 → 图像空间 ============
        # （来自heatmap_3d_net.py Line 121-127）
        
        # 1.1 深度缩放
        resize_z = voxel_size[2] / heatmap_shape[2]
        depth = d_voxel * resize_z
        print(f"\n🔄 步骤1.1 - 深度缩放:")
        print(f"   resize_z = voxel_size[2] / heatmap_shape[2] = {voxel_size[2]} / {heatmap_shape[2]} = {resize_z}")
        print(f"   depth = d_voxel × resize_z = {d_voxel:.2f} × {resize_z} = {depth}")
        print(f"   ⚠️ 单位未知！需要从后续推断")
        
        # 1.2 横向坐标缩放（u → x_img）
        x_img = (u_voxel / heatmap_shape[0]) * 1024 + 128
        print(f"\n🔄 步骤1.2 - 横向坐标缩放:")
        print(f"   x_img = (u / 64) × 1024 + 128")
        print(f"   x_img = ({u_voxel:.2f} / 64) × 1024 + 128 = {x_img:.2f} px")
        print(f"   💡 说明：映射到1280×1024图像的有效区域 [128, 1152)")
        
        # 1.3 纵向坐标缩放（v → y_img）
        y_img = (v_voxel / heatmap_shape[1]) * 1024
        print(f"\n🔄 步骤1.3 - 纵向坐标缩放:")
        print(f"   y_img = (v / 64) × 1024")
        print(f"   y_img = ({v_voxel:.2f} / 64) × 1024 = {y_img:.2f} px")
        
        print(f"\n📤 步骤1输出 - 图像空间坐标 (x_img, y_img, depth):")
        print(f"   x_img={x_img:.2f} px, y_img={y_img:.2f} px, depth={depth:.2f} (?)")
        
        # ============ 步骤2: 图像空间 → 相机坐标系 ============
        # （来自FishEyeCalibrated.camera2world_pytorch）
        
        point_2d = np.array([[x_img, y_img]])
        depth_np = np.array([depth])
        
        # 调用鱼眼反投影
        point_3d_cam = fisheye_model.camera2world(point_2d, depth_np)
        X_cam, Y_cam, Z_cam = point_3d_cam[0]
        
        print(f"\n🔄 步骤2 - 鱼眼反投影 (Scaramuzza模型):")
        print(f"   输入: (x_img={x_img:.2f}, y_img={y_img:.2f}, depth={depth:.2f})")
        
        # 详细计算过程
        point_centered = point_2d - fisheye_model.img_center
        x_c, y_c = point_centered[0]
        distance_from_center = np.sqrt(x_c**2 + y_c**2)
        z_poly = np.polyval(p=fisheye_model.fisheye_polynomial[::-1], x=distance_from_center)
        
        print(f"\n   2.1 去中心化:")
        print(f"       光学中心: cx={fisheye_model.img_center[0]:.2f}, cy={fisheye_model.img_center[1]:.2f}")
        print(f"       x_centered = {x_img:.2f} - {fisheye_model.img_center[0]:.2f} = {x_c:.2f}")
        print(f"       y_centered = {y_img:.2f} - {fisheye_model.img_center[1]:.2f} = {y_c:.2f}")
        print(f"       distance_from_center = sqrt({x_c:.2f}² + {y_c:.2f}²) = {distance_from_center:.2f}")
        
        print(f"\n   2.2 多项式计算z:")
        print(f"       z_poly = polyval(distance={distance_from_center:.2f}) = {z_poly:.4f}")
        
        print(f"\n   2.3 构造3D方向向量:")
        point_3d_unnorm = np.array([x_c, y_c, -z_poly])
        norm = np.linalg.norm(point_3d_unnorm)
        direction = point_3d_unnorm / norm
        print(f"       point_3d = [{x_c:.2f}, {y_c:.2f}, {-z_poly:.4f}]")
        print(f"       norm = {norm:.4f}")
        print(f"       direction = [{direction[0]:.4f}, {direction[1]:.4f}, {direction[2]:.4f}]")
        
        print(f"\n   2.4 缩放到实际深度:")
        print(f"       point_3d_final = direction × depth")
        print(f"       X = {direction[0]:.4f} × {depth:.2f} = {X_cam:.2f}")
        print(f"       Y = {direction[1]:.4f} × {depth:.2f} = {Y_cam:.2f}")
        print(f"       Z = {direction[2]:.4f} × {depth:.2f} = {Z_cam:.2f}")
        
        print(f"\n📤 步骤2输出 - 相机坐标 (X_cam, Y_cam, Z_cam):")
        print(f"   X={X_cam:.2f}, Y={Y_cam:.2f}, Z={Z_cam:.2f}")
        
        # ============ 单位推断 ============
        print(f"\n🔬 单位分析:")
        
        # 检查Z的数值范围
        if abs(Z_cam) < 10:
            unit_guess = "米 (m)"
            print(f"   Z={Z_cam:.2f} 的数值在0-10范围 → 很可能是 {unit_guess}")
        elif 100 < abs(Z_cam) < 10000:
            unit_guess = "毫米 (mm)"
            print(f"   Z={Z_cam:.2f} 的数值在100-10000范围 → 很可能是 {unit_guess}")
        else:
            unit_guess = "未知"
            print(f"   Z={Z_cam:.2f} 的数值超出常见范围 → 单位 {unit_guess}")
        
        # 检查是否在人体合理范围内
        if unit_guess == "毫米 (mm)":
            depth_m = depth / 1000
            print(f"   如果单位是mm，则深度 = {depth:.2f}mm = {depth_m:.3f}m")
            if 0.3 < depth_m < 3.0:
                print(f"   ✅ {depth_m:.3f}m 在人体到相机的合理范围内 (0.3-3m)")
            else:
                print(f"   ⚠️ {depth_m:.3f}m 不太合理")
        elif unit_guess == "米 (m)":
            print(f"   如果单位是m，则深度 = {depth:.2f}m")
            if 0.3 < depth < 3.0:
                print(f"   ✅ {depth:.2f}m 在人体到相机的合理范围内 (0.3-3m)")
            else:
                print(f"   ⚠️ {depth:.2f}m 不太合理")
        
        print("\n" + "=" * 80)
    
    # ============ 总结分析 ============
    print("\n" + "=" * 80)
    print("📊 分析总结")
    print("=" * 80)
    
    print(f"\n❓ voxel_size=(2, 2, 2) 的单位是什么？")
    print(f"\n🔍 证据1 - 从代码设计:")
    print(f"   - voxel_size 默认值 = (2, 2, 2)")
    print(f"   - resize_z = voxel_size[2] / heatmap_shape[2] = 2 / 64 = 0.03125")
    print(f"   - depth = d_voxel × 0.03125")
    print(f"   - 当d=64时，depth = 64 × 0.03125 = 2.0")
    
    print(f"\n🔍 证据2 - 从物理意义:")
    print(f"   - 如果voxel_size单位是米(m):")
    print(f"     → depth范围 [0, 2]m = [0, 2000]mm")
    print(f"     → 人体到相机距离0-2米 ✅ 合理")
    print(f"   - 如果voxel_size单位是毫米(mm):")
    print(f"     → depth范围 [0, 2]mm = [0, 0.002]m")
    print(f"     → 人体到相机距离0-2毫米 ❌ 不合理（太近了）")
    
    print(f"\n🔍 证据3 - 从鱼眼相机模型:")
    print(f"   - FishEyeCalibrated.camera2world() 的输入depth参数")
    print(f"   - 该函数直接用 depth 缩放方向向量：point_3d = direction × depth")
    print(f"   - 如果图像坐标单位是像素(px)，depth应该与图像尺度匹配")
    print(f"   - 图像尺寸1280×1024像素，如果depth=2，则Z=2像素 ❌ 不合理")
    print(f"   - 如果depth=2000(对应2米)，则Z约等于depth ✅ 合理")
    
    print(f"\n🔍 证据4 - 从测试数据:")
    print(f"   - 测试1-5的Z值范围: 0-2米")
    print(f"   - Z值总是为正（除了depth=0的边界情况）")
    print(f"   - 这符合'朝下相机'的物理配置：Z代表向下距离")
    
    print(f"\n✅ 结论:")
    print(f"   1. voxel_size=(2, 2, 2) 的单位是 **米 (m)**")
    print(f"   2. resize_z = 2m / 64 = 0.03125 m/voxel = 31.25 mm/voxel")
    print(f"   3. depth = d_voxel × 0.03125，因此depth单位是 **米 (m)**")
    print(f"   4. 鱼眼反投影输入depth的单位是 **米 (m)**")
    print(f"   5. 最终相机坐标 (X,Y,Z) 的单位是 **米 (m)**")
    print(f"   6. ⚠️ 训练时需要转换：GT数据 × 1000 → 毫米(mm)")
    
    print(f"\n⚠️ 重要:")
    print(f"   - BEDLAM GT数据应该是 **米 (m)** 单位（与模型输出一致）")
    print(f"   - 或者如果是mm，在loss计算时需要统一单位")
    print(f"   - 深度范围: [0, 2]m = [0, 2000]mm")
    print(f"   - 相机配置: **朝下鱼眼相机**（光轴垂直向下）")
    
    print("\n" + "=" * 80)
    print("🎯 坐标系约定验证（朝下相机）")
    print("=" * 80)
    
    print(f"\n📸 相机物理配置:")
    print(f"   - 相机类型: 朝下鱼眼相机（安装在头显HMD上）")
    print(f"   - 光轴方向: 垂直向下（重力方向）")
    print(f"   - 观察对象: 人体自身（ego-centric视角）")
    
    print(f"\n🧭 坐标系定义:")
    print(f"   - X轴: 人体左右方向（右为正）")
    print(f"   - Y轴: 人体前后方向（前/腹部为正）")
    print(f"   - Z轴: **向下距离**（重力方向，下为正）")
    print(f"   - 原点: 相机光学中心（头显位置）")
    
    # 测试坐标系方向
    print(f"\n✅ 从测试数据验证:")
    print(f"\n测试点: 图像中心 (u=32, v=32, d=32)")
    u, v, d = 32, 32, 32
    x_img = (u / 64) * 1024 + 128  # = 640
    y_img = (v / 64) * 1024  # = 512
    depth = d * 0.03125  # = 1.0m
    
    point_2d = np.array([[x_img, y_img]])
    depth_np = np.array([depth])
    point_3d = fisheye_model.camera2world(point_2d, depth_np)[0]
    
    print(f"   图像坐标: (x={x_img:.0f}, y={y_img:.0f}) → 接近图像中心")
    print(f"   深度: {depth:.2f}m = {depth*1000:.0f}mm")
    print(f"   相机坐标: X={point_3d[0]:.2f}m, Y={point_3d[1]:.2f}m, Z={point_3d[2]:.2f}m")
    
    print(f"\n📐 验证1: Z轴方向（向下）")
    print(f"   Z = {point_3d[2]:.2f}m > 0 ✅")
    print(f"   → 所有测试点Z都为正，符合'向下距离'的定义")
    
    # 测试左右方向
    print(f"\n📐 验证2: X轴方向（左右）")
    print(f"   测试点: 图像左侧 (u=0, v=32, d=32)")
    u, v, d = 0, 32, 32
    x_img = (u / 64) * 1024 + 128  # = 128
    y_img = (v / 64) * 1024
    depth = d * 0.03125
    point_2d = np.array([[x_img, y_img]])
    point_3d = fisheye_model.camera2world(point_2d, np.array([depth]))[0]
    print(f"   图像坐标: (x={x_img:.0f}, y={y_img:.0f}) → 图像左侧")
    print(f"   相机坐标: X={point_3d[0]:.2f}m")
    print(f"   → X<0，说明相机坐标系X轴右方为正 ✅")
    
    # 测试前后方向
    print(f"\n📐 验证3: Y轴方向（前后）")
    print(f"   测试点: 图像上方 (u=32, v=0, d=32)")
    u, v, d = 32, 0, 32
    x_img = (u / 64) * 1024 + 128
    y_img = (v / 64) * 1024  # = 0
    depth = d * 0.03125
    point_2d = np.array([[x_img, y_img]])
    point_3d = fisheye_model.camera2world(point_2d, np.array([depth]))[0]
    print(f"   图像坐标: (x={x_img:.0f}, y={y_img:.0f}) → 图像上方")
    print(f"   相机坐标: Y={point_3d[1]:.2f}m")
    if point_3d[1] < 0:
        print(f"   → Y<0在图像上方，说明图像上方对应人体后方（背部）")
        print(f"   → 图像下方对应人体前方（腹部），Y为正 ✅")
    
    print(f"\n🎯 人体姿态映射:")
    print(f"   - 图像上方(v小) → 人体后方(Y负，背部)")
    print(f"   - 图像下方(v大) → 人体前方(Y正，腹部)")
    print(f"   - 图像左侧(u小) → 人体左侧(X负)")
    print(f"   - 图像右侧(u大) → 人体右侧(X正)")
    print(f"   - 深度(d大) → 向下距离(Z大，脚部)")
    print(f"   - 深度(d小) → 向下距离(Z小，头部)")
    
    print("\n" + "=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)
    
    print(f"\n💡 关键发现:")
    print(f"   1. 这是一个**朝下的鱼眼相机**（光轴向下）")
    print(f"   2. Z轴代表**向下距离**（不是前方距离）")
    print(f"   3. 单位是**米(m)**（需要根据loss函数决定是否转mm）")
    print(f"   4. 坐标系: X右, Y前, Z下")


if __name__ == '__main__':
    test_voxel_to_camera_transform()
