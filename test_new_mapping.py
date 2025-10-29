"""
验证修改后的坐标映射（去除+128偏移）

修改前：x_img = u / 64 * 1024 + 128  (范围 [128, 1152))
修改后：x_img = u / 64 * 1024        (范围 [0, 1024))
"""

import torch
import numpy as np
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated

print("=" * 80)
print("🔬 验证：去除+128偏移后的坐标映射（1024×1024图像）")
print("=" * 80)

fisheye_model_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
fisheye_model = FishEyeCameraCalibrated(fisheye_model_path)

print(f"\n📸 相机参数:")
print(f"   光学中心: (cx={fisheye_model.img_center[0]:.2f}, cy={fisheye_model.img_center[1]:.2f})")
print(f"   图像尺寸: {fisheye_model.img_center}")

print(f"\n🆕 新的映射公式（BEDLAM 1024×1024）:")
print(f"   x_img = u / 64 × 1024      (范围 [0, 1024))")
print(f"   y_img = v / 64 × 1024      (范围 [0, 1024))")
print(f"   depth = d × 0.03125 (米)")

print(f"\n🔄 对比：旧公式 vs 新公式")
print(f"   旧: x_img = u / 64 × 1024 + 128  (适配1280×1024图像)")
print(f"   新: x_img = u / 64 × 1024        (适配1024×1024图像)")

# ============ 测试用例 ============
# 直接使用图像坐标（温和的测试点）
# (x_img, y_img, depth, 描述)
test_cases = [
    # 中心点
    (512, 512, 1.0, "中心点"),
    
    # 四等分点（距离中心256像素）
    (256, 512, 1.0, "左侧1/4"),
    (768, 512, 1.0, "右侧3/4"),
    (512, 256, 1.0, "上方1/4"),
    (512, 768, 1.0, "下方3/4"),
    
    # 对角四等分点
    (256, 256, 1.0, "左上1/4"),
    (768, 256, 1.0, "右上3/4"),
    (256, 768, 1.0, "左下1/4"),
    (768, 768, 1.0, "右下3/4"),
]

print("\n" + "=" * 80)
print("📊 测试结果")
print("=" * 80)

print(f"\n{'位置':<10} {'x_img':<10} {'y_img':<10} {'depth':<10} {'X_cam':<10} {'Y_cam':<10} {'Z_cam':<10} {'norm':<10}")
print("-" * 80)

for x_img, y_img, depth, desc in test_cases:
    
    # 鱼眼反投影
    point_xy = torch.tensor([[x_img, y_img]], dtype=torch.float32)
    depth_tensor = torch.tensor([depth], dtype=torch.float32)
    point_3d_cam = fisheye_model.camera2world_pytorch(point_xy, depth_tensor)
    X, Y, Z = point_3d_cam[0].numpy()
    
    # 计算norm
    norm = np.sqrt(X**2 + Y**2 + Z**2)
    
    print(f"{desc:<10} {x_img:<10.2f} {y_img:<10.2f} {depth:<10.2f} {X:<10.4f} {Y:<10.4f} {Z:<10.4f} {norm:<10.4f}")

print("\n" + "=" * 80)
print("🔍 分析")
print("=" * 80)

print(f"\n✅ 坐标映射规律:")
print(f"   - X轴: 图像左(x小) → X负, 图像右(x大) → X正")
print(f"   - Y轴: 图像上(y小) → Y负, 图像下(y大) → Y正")
print(f"   - Z轴: 光轴方向（朝下），温和测试点应该大部分Z>0")

print(f"\n💡 与相机光学中心的关系:")
print(f"   光学中心: (cx={fisheye_model.img_center[0]:.2f}, cy={fisheye_model.img_center[1]:.2f})")
print(f"   图像中心: (512, 512)")
print(f"   ⚠️ 注意：光学中心 ≠ 图像中心")
print(f"   → 这是正常的，鱼眼相机的光学中心可能不在图像中央")

print(f"\n🎯 关键理解:")
print(f"   1. 去除+128后，映射直接对应1024×1024图像")
print(f"   2. 体素空间(0,0) → 图像左上角(0,0)")
print(f"   3. 体素空间(64,64) → 图像右下角(1024,1024)")
print(f"   4. 坐标系仍然是: X右, Y下, Z光轴")

print("\n" + "=" * 80)
print("✅ 修改验证完成！")
print("=" * 80)
