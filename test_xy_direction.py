"""
正确的XY方向测试：基于正确的u,v映射

关键理解：
- u = width_coord  → x_img (图像横坐标)
- v = height_coord → y_img (图像纵坐标)
- d = depth_coord  → depth (深度)
"""

import numpy as np
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.utils.fisheye_camera.FishEyeCalibrated import FishEyeCameraCalibrated

print("=" * 80)
print("🧭 相机坐标系X和Y方向的正确测试")
print("=" * 80)

# 加载鱼眼相机模型
fisheye_model_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
fisheye_model = FishEyeCameraCalibrated(fisheye_model_path)

print(f"\n📸 相机参数:")
print(f"  - 光学中心: cx={fisheye_model.img_center[0]:.2f}, cy={fisheye_model.img_center[1]:.2f}")
print(f"  - 图像尺寸: {fisheye_model.img_size[0]:.0f} × {fisheye_model.img_size[1]:.0f}")

print(f"\n🧮 坐标变换公式（从代码）:")
print(f"  x_img = u / 64 × 1024 + 128")
print(f"  y_img = v / 64 × 1024")
print(f"  depth = d × 0.03125 (米)")

# ============ 测试点设计 ============
test_cases = [
    # (u, v, d, 描述, 期望的物理位置)
    (32, 32, 32, "图像中心", "身体中心"),
    (0, 32, 32, "图像左侧", "人体左侧或右侧？"),
    (63.99, 32, 32, "图像右侧", "人体右侧或左侧？"),
    (32, 0, 32, "图像上方", "人体后方或前方？"),
    (32, 63.99, 32, "图像下方", "人体前方或后方？"),
]

print("\n" + "=" * 80)
print("🔬 系统性测试：理解X和Y的物理方向")
print("=" * 80)

results = []

for u, v, d, img_desc, physical_desc in test_cases:
    # 体素坐标 → 图像坐标
    x_img = u / 64 * 1024 + 128
    y_img = v / 64 * 1024
    depth = d * 0.03125  # 米
    
    # 图像坐标 → 相机坐标
    point_2d = np.array([[x_img, y_img]])
    point_3d = fisheye_model.camera2world(point_2d, np.array([depth]))[0]
    X, Y, Z = point_3d
    
    results.append({
        'u': u, 'v': v, 'd': d,
        'x_img': x_img, 'y_img': y_img, 'depth': depth,
        'X': X, 'Y': Y, 'Z': Z,
        'img_desc': img_desc,
        'physical_desc': physical_desc
    })
    
    print(f"\n【测试】{img_desc}")
    print(f"  体素坐标: (u={u:.2f}, v={v:.2f}, d={d:.2f})")
    print(f"  ↓")
    print(f"  图像坐标: (x={x_img:.0f}px, y={y_img:.0f}px, depth={depth:.2f}m)")
    print(f"  ↓")
    print(f"  相机坐标: (X={X:.3f}m, Y={Y:.3f}m, Z={Z:.3f}m)")
    print(f"  期望位置: {physical_desc}")

print("\n" + "=" * 80)
print("📊 对比分析：推断X和Y的物理方向")
print("=" * 80)

# 分析X轴方向
print("\n🔍 分析1: X轴方向（对应图像x/横向）")
center = results[0]
left = results[1]
right = results[2]

print(f"  中心点: x_img={center['x_img']:.0f} → X={center['X']:.3f}m")
print(f"  左侧点: x_img={left['x_img']:.0f} → X={left['X']:.3f}m")
print(f"  右侧点: x_img={right['x_img']:.0f} → X={right['X']:.3f}m")

if left['X'] < center['X'] < right['X']:
    print(f"\n  ✅ 结论: X从左到右递增")
    print(f"  → 图像左侧(x小) → X负 → 对应人体某侧")
    print(f"  → 图像右侧(x大) → X正 → 对应人体另一侧")
    print(f"  → X轴方向: 图像右方为正")
elif right['X'] < center['X'] < left['X']:
    print(f"\n  ⚠️ X从右到左递增（不太常见）")
else:
    print(f"\n  ❓ X值变化不规律，需要检查")

# 分析Y轴方向
print(f"\n🔍 分析2: Y轴方向（对应图像y/纵向）")
top = results[3]
bottom = results[4]

print(f"  中心点: y_img={center['y_img']:.0f} → Y={center['Y']:.3f}m")
print(f"  上方点: y_img={top['y_img']:.0f} → Y={top['Y']:.3f}m")
print(f"  下方点: y_img={bottom['y_img']:.0f} → Y={bottom['Y']:.3f}m")

if top['Y'] < center['Y'] < bottom['Y']:
    print(f"\n  ✅ 结论: Y从上到下递增")
    print(f"  → 图像上方(y小) → Y负 → 对应人体某侧")
    print(f"  → 图像下方(y大) → Y正 → 对应人体另一侧")
    print(f"  → Y轴方向: 图像下方为正")
elif bottom['Y'] < center['Y'] < top['Y']:
    print(f"\n  ⚠️ Y从下到上递增")
    print(f"  → 图像上方(y小) → Y正")
    print(f"  → 图像下方(y大) → Y负")
    print(f"  → Y轴方向: 图像上方为正")
else:
    print(f"\n  ❓ Y值变化不规律，需要检查")

# 分析Z轴方向
print(f"\n🔍 分析3: Z轴方向（深度）")
print(f"  所有测试点的Z值:")
for r in results:
    print(f"    d={r['d']:.2f} → depth={r['depth']:.2f}m → Z={r['Z']:.3f}m")

if all(r['Z'] > 0 for r in results):
    print(f"\n  ✅ 所有Z值为正，符合'朝下相机'的预期")
    print(f"  → Z轴方向: 向下为正（重力方向）")

print("\n" + "=" * 80)
print("🎯 最终的坐标系定义")
print("=" * 80)

print(f"\n相机坐标系（朝下鱼眼相机）:")
print(f"""
    观察方向: 从上往下看（鱼眼相机光轴垂直向下）
    
    图像坐标系:
        0 ----x_img---→ 1280 (横向)
        |
        y_img
        |
        ↓
        1024 (纵向)
    
    相机坐标系:
        - X轴: 对应图像x方向（横向）
          {'→ 图像右方为正' if left['X'] < right['X'] else '→ 图像左方为正'}
          
        - Y轴: 对应图像y方向（纵向）
          {'→ 图像下方为正' if top['Y'] < bottom['Y'] else '→ 图像上方为正'}
          
        - Z轴: 向下距离（重力方向）
          → 向下为正 ✅
""")

print(f"\n物理意义（人体视角）:")
print(f"  假设人面向图像'下方'站立（头在图像'上方'）:")

if left['X'] < right['X']:
    print(f"  - X轴: 图像左→右 = X负→正 = 人体左→右")
    x_meaning = "右"
else:
    print(f"  - X轴: 图像左→右 = X正→负 = 人体右→左")
    x_meaning = "左"

if top['Y'] < bottom['Y']:
    print(f"  - Y轴: 图像上→下 = Y负→正")
    print(f"    由于图像上方=头部，下方=脚部")
    print(f"    所以Y负=头部侧，Y正=脚部侧")
    print(f"    ⚠️ 这不是前后，而是上下！需要重新理解")
    y_meaning = "图像纵向"
else:
    print(f"  - Y轴: 图像上→下 = Y正→负")
    print(f"    这个比较奇怪，需要进一步分析")
    y_meaning = "未知"

print(f"  - Z轴: 向下距离（头部→脚部方向）")

print(f"\n⚠️ 关键发现:")
print(f"  鱼眼相机是朝下的，所以:")
print(f"  - 图像的x方向 ≈ 人体的左右")
print(f"  - 图像的y方向 ≈ 人体的... 需要结合实际姿态理解")
print(f"  - Z方向 = 向下距离（确定）")

print("\n" + "=" * 80)
print(f"📝 需要查看实际BEDLAM数据来最终确认物理方向！")
print("=" * 80)
