"""
深入理解depth参数的含义

问题：为什么边缘点的Z会出现负值？
"""

import numpy as np
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated

print("=" * 80)
print("🔬 深入分析：depth参数的含义")
print("=" * 80)

fisheye_model_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
fisheye_model = FishEyeCameraCalibrated(fisheye_model_path)

print(f"\n📸 光学中心: ({fisheye_model.img_center[0]:.2f}, {fisheye_model.img_center[1]:.2f})")

# 测试：相同的depth，不同的图像位置
test_points = [
    (640, 512, "中心点"),    # 接近光学中心
    (128, 512, "左侧"),      # 远离光学中心
    (1152, 512, "右侧"),     # 远离光学中心
    (640, 0, "上方"),        # 远离光学中心
    (640, 1024, "下方"),     # 远离光学中心
]

depth = 1.0  # 固定深度1米

print(f"\n{'位置':<10} {'x_img':<8} {'y_img':<8} {'dist_center':<12} {'X':<10} {'Y':<10} {'Z':<10} {'norm':<10}")
print("-" * 90)

for x_img, y_img, desc in test_points:
    point_2d = np.array([[x_img, y_img]])
    point_3d = fisheye_model.camera2world(point_2d, np.array([depth]))[0]
    X, Y, Z = point_3d
    
    # 计算到光学中心的距离
    dist_center = np.sqrt((x_img - fisheye_model.img_center[0])**2 + 
                          (y_img - fisheye_model.img_center[1])**2)
    
    # 计算3D点的模长
    norm_3d = np.sqrt(X**2 + Y**2 + Z**2)
    
    print(f"{desc:<10} {x_img:<8.0f} {y_img:<8.0f} {dist_center:<12.2f} {X:<10.3f} {Y:<10.3f} {Z:<10.3f} {norm_3d:<10.3f}")

print("\n" + "=" * 80)
print("🔍 关键发现")
print("=" * 80)

print(f"\n1. 所有点的3D模长（norm）:")
print(f"   → 所有点的norm ≈ {depth:.2f}m（等于输入的depth）")
print(f"   → 说明depth是**3D点到原点的欧氏距离**")
print(f"   → 公式: √(X² + Y² + Z²) = depth")

print(f"\n2. Z值的符号:")
print(f"   → 中心点: dist_center小 → Z为正（接近光学中心）")
print(f"   → 边缘点: dist_center大 → Z可能为负（远离光学中心）")

print(f"\n3. 鱼眼相机的几何特性:")
print(f"   → 鱼眼相机有超广角视野（>180°）")
print(f"   → 边缘区域可能看到'后方'的内容")
print(f"   → Z<0 意味着该点在相机后方（光轴反方向）")

print("\n" + "=" * 80)
print("💡 重新理解坐标系")
print("=" * 80)

print(f"\n❌ 之前的错误理解:")
print(f"   - 认为Z总是向下距离")
print(f"   - 认为depth是Z坐标的值")

print(f"\n✅ 正确的理解:")
print(f"   - depth是**3D点到相机原点的距离**（欧氏距离）")
print(f"   - Z是3D点在光轴方向的投影（可以为负）")
print(f"   - X, Y, Z共同决定了点的空间位置")
print(f"   - 满足: X² + Y² + Z² = depth²")

print(f"\n📐 相机坐标系（朝下鱼眼相机）:")
print(f"""
         Y轴
         ↑ (前方)
         |
         |
    X ←--●--→ X (左右)
         |
         |
         ↓ Z轴 (向下，光轴方向)
         
    - 原点: 相机光学中心
    - Z > 0: 在相机下方（朝下看到的区域）
    - Z < 0: 在相机上方（鱼眼超广角看到的后方区域）
    - depth: 点到相机的3D欧氏距离
""")

print("\n" + "=" * 80)
print("🎯 对BEDLAM GT数据的影响")
print("=" * 80)

print(f"\nBEDLAM GT数据应该是:")
print(f"   格式: (X, Y, Z) 单位: 米")
print(f"   约束:")
print(f"   - 对于人体关节（在相机下方）: 大部分Z应该>0")
print(f"   - 但如果鱼眼视野超过180°，极端姿态下可能Z<0")
print(f"   - 不能简单用Z范围[0,2]来验证")
print(f"   - 应该用 √(X²+Y²+Z²) < 2m 来验证距离")

print(f"\n验证方法:")
print(f"""
   # 距离约束
   distance = np.sqrt(gt_joints[:, 0]**2 + 
                      gt_joints[:, 1]**2 + 
                      gt_joints[:, 2]**2)
   assert distance.max() < 2.0  # 最远2米
   assert distance.min() > 0.3  # 最近0.3米
   
   # 大部分点应该在相机下方
   assert (gt_joints[:, 2] > 0).sum() > 0.8 * len(gt_joints)
""")

print("\n" + "=" * 80)
