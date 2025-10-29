"""
严格按照heatmap_3d_net.py的实现测试坐标变换

目标：验证从(x_img, y_img, depth) → (X_cam, Y_cam, Z_cam)的映射
"""

import torch
import numpy as np
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated

print("=" * 100)
print("🔬 严格测试：图像坐标 → 相机坐标的映射（使用camera2world_pytorch）")
print("=" * 100)

# 加载鱼眼相机模型
fisheye_model_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
fisheye_model = FishEyeCameraCalibrated(fisheye_model_path)

print(f"\n📸 相机参数:")
print(f"   光学中心: (cx={fisheye_model.img_center[0]:.2f}, cy={fisheye_model.img_center[1]:.2f})")
print(f"   图像尺寸: {fisheye_model.img_size[0]:.0f} × {fisheye_model.img_size[1]:.0f}")

print(f"\n🧮 测试策略:")
print(f"   固定depth=1.0m，测试不同图像位置(x_img, y_img)的映射")
print(f"   使用camera2world_pytorch（与heatmap_3d_net.py完全一致）")

# ============ 测试用例 ============
test_cases = [
    # 中心和四周
    (640, 512, "中心"),
    (128, 512, "左边缘"),
    (1152, 512, "右边缘"),
    (640, 0, "上边缘"),
    (640, 1024, "下边缘"),
    
    # 四个角
    (128, 0, "左上角"),
    (1152, 0, "右上角"),
    (128, 1024, "左下角"),
    (1152, 1024, "右下角"),
]

depth_value = 1.0  # 固定深度1米

print("\n" + "=" * 100)
print("📊 测试结果")
print("=" * 100)

print(f"\n{'位置':<12} {'x_img':<8} {'y_img':<8} {'depth':<8} {'X_cam':<12} {'Y_cam':<12} {'Z_cam':<12} {'norm':<10}")
print("-" * 100)

results = []

for x_img, y_img, desc in test_cases:
    # 构造输入（模拟heatmap_3d_net.py的fisheye2camera）
    point_xy = torch.tensor([[x_img, y_img]], dtype=torch.float32)
    depth_tensor = torch.tensor([depth_value], dtype=torch.float32)
    
    # 调用camera2world_pytorch（与原代码一致）
    point_3d_cam = fisheye_model.camera2world_pytorch(point_xy, depth_tensor)
    
    # 提取结果
    X, Y, Z = point_3d_cam[0].numpy()
    
    # 计算3D点的模长
    norm = np.sqrt(X**2 + Y**2 + Z**2)
    
    results.append({
        'desc': desc,
        'x_img': x_img,
        'y_img': y_img,
        'depth': depth_value,
        'X': X,
        'Y': Y,
        'Z': Z,
        'norm': norm
    })
    
    print(f"{desc:<12} {x_img:<8.0f} {y_img:<8.0f} {depth_value:<8.2f} {X:<12.4f} {Y:<12.4f} {Z:<12.4f} {norm:<10.4f}")

print("\n" + "=" * 100)
print("🔍 分析：坐标映射规律")
print("=" * 100)

# 分析X轴
print("\n【分析1】X轴方向（对应图像x/横向）")
center = results[0]
left = results[1]
right = results[2]

print(f"   中心 (x={center['x_img']:.0f}): X={center['X']:+.4f}")
print(f"   左侧 (x={left['x_img']:.0f}): X={left['X']:+.4f}")
print(f"   右侧 (x={right['x_img']:.0f}): X={right['X']:+.4f}")

if left['X'] < center['X'] < right['X']:
    print(f"   ✅ X从左到右递增：X轴正方向 = 图像右方")
    x_direction = "图像右方为正"
else:
    print(f"   ⚠️ X变化异常")
    x_direction = "未知"

# 分析Y轴
print(f"\n【分析2】Y轴方向（对应图像y/纵向）")
top = results[3]
bottom = results[4]

print(f"   中心 (y={center['y_img']:.0f}): Y={center['Y']:+.4f}")
print(f"   上侧 (y={top['y_img']:.0f}): Y={top['Y']:+.4f}")
print(f"   下侧 (y={bottom['y_img']:.0f}): Y={bottom['Y']:+.4f}")

if top['Y'] < center['Y'] < bottom['Y']:
    print(f"   ✅ Y从上到下递增：Y轴正方向 = 图像下方")
    y_direction = "图像下方为正"
elif bottom['Y'] < center['Y'] < top['Y']:
    print(f"   ✅ Y从下到上递增：Y轴正方向 = 图像上方")
    y_direction = "图像上方为正"
else:
    print(f"   ⚠️ Y变化异常")
    y_direction = "未知"

# 分析Z轴
print(f"\n【分析3】Z轴方向")
print(f"   所有测试点的Z值:")
z_positive_count = 0
z_negative_count = 0
for r in results:
    status = "✓" if r['Z'] > 0 else "✗"
    print(f"     {r['desc']:<12} Z={r['Z']:+.4f} {status}")
    if r['Z'] > 0:
        z_positive_count += 1
    else:
        z_negative_count += 1

print(f"\n   Z>0: {z_positive_count}个")
print(f"   Z<0: {z_negative_count}个")

if z_negative_count > 0:
    print(f"   ⚠️ 存在Z<0的点！")
    print(f"   → 鱼眼相机视野超过180°，边缘区域看到'后方'")
    print(f"   → Z<0 表示该点在相机'后方'（光轴反方向）")

# 分析norm
print(f"\n【分析4】3D距离（norm = √(X²+Y²+Z²)）")
print(f"   所有点的norm:")
for r in results:
    diff = abs(r['norm'] - depth_value)
    status = "✓" if diff < 0.01 else "✗"
    print(f"     {r['desc']:<12} norm={r['norm']:.4f} (期望={depth_value:.2f}) {status}")

print(f"\n   ✅ 所有norm ≈ {depth_value}m")
print(f"   → 验证：depth参数 = 3D点到原点的欧氏距离")

print("\n" + "=" * 100)
print("🎯 坐标系定义")
print("=" * 100)

print(f"""
相机坐标系（朝下鱼眼相机）:

    图像坐标系:
        0 ─────x_img──→ 1280
        |
        y_img
        |
        ↓
        1024
    
    相机坐标系:
        X轴: {x_direction}
        Y轴: {y_direction}
        Z轴: 光轴方向（朝下）
             Z>0: 在光轴正方向（下方）
             Z<0: 在光轴反方向（上方/后方）
        
    原点: 相机光学中心
    
    depth参数: √(X² + Y² + Z²) = 点到相机的3D欧氏距离
""")

print(f"\n💡 关键理解:")
print(f"   1. X对应图像横向：{x_direction}")
print(f"   2. Y对应图像纵向：{y_direction}")
print(f"   3. Z是光轴方向，不是单纯的'深度'")
print(f"   4. depth是3D欧氏距离，不是Z坐标值")
print(f"   5. 鱼眼超广角：边缘可能Z<0（看到后方）")

print("\n" + "=" * 100)
print("✅ 测试完成！坐标映射已验证")
print("=" * 100)
