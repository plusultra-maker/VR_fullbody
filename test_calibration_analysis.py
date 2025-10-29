"""
深度分析：原始1280×1024标定文件的假设

检查原始标定文件是否真的假设了1280宽度，
以及BEDLAM预处理时是否进行了特定的裁剪操作。
"""
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

import numpy as np
import torch
from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated

print("=" * 80)
print("🔍 深度分析：原始标定文件与BEDLAM图像的关系")
print("=" * 80)

# 加载两个标定文件对比
fisheye_1280 = FishEyeCameraCalibrated('mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json')
fisheye_1024 = FishEyeCameraCalibrated('mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json')

print(f"\n📸 原始标定 (1280×1024):")
print(f"   图像尺寸: {fisheye_1280.img_size}")
print(f"   光学中心: (cx={fisheye_1280.img_center[0]:.2f}, cy={fisheye_1280.img_center[1]:.2f})")
print(f"   图像圆半径: 512.0")

print(f"\n📸 调整后标定 (1024×1024):")
print(f"   图像尺寸: {fisheye_1024.img_size}")
print(f"   光学中心: (cx={fisheye_1024.img_center[0]:.2f}, cy={fisheye_1024.img_center[1]:.2f})")
print(f"   图像圆半径: 512.0")

print(f"\n🤔 问题分析:")
print(f"   1. 原始1280×1024图像的光学中心: cx=614.67")
print(f"   2. 如果左侧裁剪128像素 → 1024×1024图像")
print(f"   3. 那么新的光学中心应该是: cx_new = 614.67 - 128 = 486.67")
print(f"   4. 但这假设了原始图像左侧有128像素的黑边")

print(f"\n💡 另一种可能性:")
print(f"   1. BEDLAM原始图像就是1024×1024")
print(f"   2. 使用1280×1024标定时，模型通过+128来适配")
print(f"   3. 我们应该检查BEDLAM是否真的使用了1280×1024标定")

print("\n" + "=" * 80)
print("🧪 实验：比较不同标定文件在同一图像点的输出")
print("=" * 80)

# 测试图像中心点 (512, 512) 在1024×1024图像中
test_point_1024 = torch.tensor([[512.0, 512.0]], dtype=torch.float32)
# 对应在1280×1024图像中应该是 (512+128, 512) = (640, 512)
test_point_1280 = torch.tensor([[640.0, 512.0]], dtype=torch.float32)
depth = torch.tensor([1.0], dtype=torch.float32)

result_1024 = fisheye_1024.camera2world_pytorch(test_point_1024, depth)
result_1280 = fisheye_1280.camera2world_pytorch(test_point_1280, depth)

print(f"\n📍 测试点: 1024×1024图像的中心 (512, 512)")
print(f"   使用1024×1024标定: X={result_1024[0,0]:.4f}, Y={result_1024[0,1]:.4f}, Z={result_1024[0,2]:.4f}")
print(f"\n📍 对应点: 1280×1024图像的 (640, 512)")
print(f"   使用1280×1024标定: X={result_1280[0,0]:.4f}, Y={result_1280[0,1]:.4f}, Z={result_1280[0,2]:.4f}")

print(f"\n🔍 差异分析:")
diff_x = abs(result_1024[0,0].item() - result_1280[0,0].item())
diff_y = abs(result_1024[0,1].item() - result_1280[0,1].item())
diff_z = abs(result_1024[0,2].item() - result_1280[0,2].item())
print(f"   ΔX = {diff_x:.4f}")
print(f"   ΔY = {diff_y:.4f}")
print(f"   ΔZ = {diff_z:.4f}")
print(f"   总差异 = {np.sqrt(diff_x**2 + diff_y**2 + diff_z**2):.4f}")

if diff_x < 0.01 and diff_y < 0.01 and diff_z < 0.01:
    print(f"\n✅ 结论: cx调整假设正确！(512,512)在1024图像 ≈ (640,512)在1280图像")
else:
    print(f"\n⚠️ 结论: 存在显著差异，可能需要进一步调查")

print("\n" + "=" * 80)
print("🎯 关键问题：BEDLAM到底期望什么样的输入？")
print("=" * 80)

print(f"\n让我们检查BEDLAM数据加载时的图像尺寸...")
print(f"建议：检查 mmpose/datasets/datasets/egocentric/bedlam_ego_dataset.py")
print(f"      看数据加载时图像是 1024×1024 还是 1280×1024")

print("\n" + "=" * 80)
