"""
测试新的1024×1024鱼眼标定文件
验证光学中心调整后X坐标对称性是否正确
"""
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

import numpy as np
import torch
from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated

print("=" * 80)
print("🔬 验证：1024×1024鱼眼标定文件（调整光学中心）")
print("=" * 80)

# 使用新的1024×1024标定文件
fisheye_model = FishEyeCameraCalibrated('mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json')

print(f"\n📸 新相机参数:")
print(f"   图像尺寸: {fisheye_model.img_size}")
print(f"   光学中心: (cx={fisheye_model.img_center[0]:.2f}, cy={fisheye_model.img_center[1]:.2f})")
print(f"   🎯 关键修改: cx从614.67调整为486.67（减去128像素偏移）")

print(f"\n🆕 坐标映射（保持不变）:")
print(f"   x_img = u / 64 × 1024      (范围 [0, 1024))")
print(f"   y_img = v / 64 × 1024      (范围 [0, 1024))")
print(f"   depth = d × 0.03125 (米)")

print(f"\n💡 预期结果:")
print(f"   - 图像中心(512, 512)应该接近X_cam=0")
print(f"   - 左右对称点(256, 512)和(768, 512)应该X_cam符号相反、绝对值接近")
print(f"   - 上下对称点(512, 256)和(512, 768)应该Y_cam符号相反、绝对值接近")

# 测试用例：温和的点位 + 对称性测试
test_cases = [
    (512, 512, 1.0, "中心点"),
    (256, 512, 1.0, "左侧1/4"),
    (768, 512, 1.0, "右侧3/4（对称）"),
    (512, 256, 1.0, "上方1/4"),
    (512, 768, 1.0, "下方3/4（对称）"),
    (384, 512, 1.0, "左侧3/8"),
    (640, 512, 1.0, "右侧5/8（对称）"),
]

print("\n" + "=" * 80)
print("📊 测试结果")
print("=" * 80)
print(f"\n{'位置':<12} {'x_img':<10} {'y_img':<10} {'depth':<10} {'X_cam':<10} {'Y_cam':<10} {'Z_cam':<10} {'norm':<10}")
print("-" * 80)

results = []
for x_img, y_img, depth, label in test_cases:
    # 转换为tensor
    point = torch.tensor([[x_img, y_img]], dtype=torch.float32)
    depth_tensor = torch.tensor([depth], dtype=torch.float32)
    
    # 鱼眼反投影
    point_3d = fisheye_model.camera2world_pytorch(point, depth_tensor)
    X, Y, Z = point_3d[0].numpy()
    
    # 计算norm验证
    norm = np.sqrt(X**2 + Y**2 + Z**2)
    
    print(f"{label:<12} {x_img:<10.2f} {y_img:<10.2f} {depth:<10.2f} {X:<10.4f} {Y:<10.4f} {Z:<10.4f} {norm:<10.4f}")
    results.append((label, x_img, y_img, X, Y, Z))

print("\n" + "=" * 80)
print("🔍 对称性分析")
print("=" * 80)

# 检查X轴对称性（y=512的点）
print("\n✅ X轴对称性检查（y=512，上下居中）:")
center_x = results[0][3]  # 中心点的X
left_1_4 = results[1][3]   # 左侧1/4的X
right_3_4 = results[2][3]  # 右侧3/4的X
left_3_8 = results[5][3]   # 左侧3/8的X
right_5_8 = results[6][3]  # 右侧5/8的X

print(f"   中心点(512): X_cam = {center_x:.4f}")
print(f"   左侧1/4(256): X_cam = {left_1_4:.4f}")
print(f"   右侧3/4(768): X_cam = {right_3_4:.4f}")
print(f"   对称性: |左侧1/4| - |右侧3/4| = {abs(abs(left_1_4) - abs(right_3_4)):.4f} (应接近0)")
print(f"\n   左侧3/8(384): X_cam = {left_3_8:.4f}")
print(f"   右侧5/8(640): X_cam = {right_5_8:.4f}")
print(f"   对称性: |左侧3/8| - |右侧5/8| = {abs(abs(left_3_8) - abs(right_5_8)):.4f} (应接近0)")

# 检查Y轴对称性（x=512的点）
print("\n✅ Y轴对称性检查（x=512，左右居中）:")
center_y = results[0][4]  # 中心点的Y
top_1_4 = results[3][4]    # 上方1/4的Y
bottom_3_4 = results[4][4] # 下方3/4的Y

print(f"   中心点(512): Y_cam = {center_y:.4f}")
print(f"   上方1/4(256): Y_cam = {top_1_4:.4f}")
print(f"   下方3/4(768): Y_cam = {bottom_3_4:.4f}")
print(f"   对称性: |上方1/4| - |下方3/4| = {abs(abs(top_1_4) - abs(bottom_3_4)):.4f} (应接近0)")

print("\n" + "=" * 80)
print("🎯 总结")
print("=" * 80)

print(f"\n1. 图像中心偏移修正:")
print(f"   旧光学中心: cx=614.67 (基于1280宽度)")
print(f"   新光学中心: cx=486.67 (基于1024宽度，减去128)")
print(f"   中心点X_cam: {center_x:.4f} (应接近0)")

print(f"\n2. 对称性验证:")
x_symmetry = abs(abs(left_1_4) - abs(right_3_4)) < 0.01
y_symmetry = abs(abs(top_1_4) - abs(bottom_3_4)) < 0.01
print(f"   X轴对称: {'✅ 通过' if x_symmetry else '❌ 失败'}")
print(f"   Y轴对称: {'✅ 通过' if y_symmetry else '❌ 失败'}")

print("\n" + "=" * 80)
print("✅ 验证完成！")
print("=" * 80)
