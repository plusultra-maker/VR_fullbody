"""
深度分析：从3D Heatmap到图像坐标的完整映射

目标：理解 u, v, d 分别对应什么维度
"""

import torch
import numpy as np

print("=" * 80)
print("🔍 Soft-argmax 3D 的维度映射分析")
print("=" * 80)

# ============ 模拟soft_argmax_3d的实现 ============
print("\n📊 Heatmap3D的shape定义:")
print("   heatmap3d.shape = (batch, joints, depth, height, width)")
print("   例如: (B, 15, 64, 64, 64)")

print("\n🧮 Soft-argmax的计算过程:")

print("\n步骤1: 提取各维度的边缘分布")
print("   accu_x = heatmap3d.sum(dim=(2, 3))  # 对depth和height求和，保留width")
print("            → shape: (B, 15, width)")
print("            → 含义: 在width维度上的概率分布")
print()
print("   accu_y = heatmap3d.sum(dim=(2, 4))  # 对depth和width求和，保留height")
print("            → shape: (B, 15, height)")
print("            → 含义: 在height维度上的概率分布")
print()
print("   accu_z = heatmap3d.sum(dim=(3, 4))  # 对height和width求和，保留depth")
print("            → shape: (B, 15, depth)")
print("            → 含义: 在depth维度上的概率分布")

print("\n步骤2: 计算期望值（坐标）")
print("   accu_x = accu_x * torch.arange(width)")
print("            → 用width索引 [0, 1, ..., 63] 加权")
print()
print("   accu_y = accu_y * torch.arange(height)")
print("            → 用height索引 [0, 1, ..., 63] 加权")
print()
print("   accu_z = accu_z * torch.arange(depth)")
print("            → 用depth索引 [0, 1, ..., 63] 加权")

print("\n步骤3: 求和得到期望坐标")
print("   coord_out = torch.cat((accu_x, accu_y, accu_z), dim=2)")
print("   coord_out.shape = (B, 15, 3)")
print("   coord_out[:, :, 0] = accu_x.sum()  # width维度的期望")
print("   coord_out[:, :, 1] = accu_y.sum()  # height维度的期望")
print("   coord_out[:, :, 2] = accu_z.sum()  # depth维度的期望")

print("\n" + "=" * 80)
print("🎯 关键结论：维度对应关系")
print("=" * 80)

print("\nHeatmap维度定义：")
print("   - dim=2: depth (深度)")
print("   - dim=3: height (高度)")
print("   - dim=4: width (宽度)")

print("\nSoft-argmax输出：")
print("   - coord[:, :, 0]: 对应 width  (横向，左右)")
print("   - coord[:, :, 1]: 对应 height (纵向，上下)")
print("   - coord[:, :, 2]: 对应 depth  (深度)")

print("\n💡 命名约定：")
print("   如果我们定义 (u, v, d)：")
print("   - u = coord[:, :, 0] = width维度  (图像横坐标)")
print("   - v = coord[:, :, 1] = height维度 (图像纵坐标)")
print("   - d = coord[:, :, 2] = depth维度  (深度)")

print("\n" + "=" * 80)
print("🔄 从体素坐标到图像坐标的变换")
print("=" * 80)

print("\n从heatmap_3d_net.py Line 121-127:")
print("""
   resize_z = voxel_size[2] / heatmap_shape[2]
   joint_coord[:, :, 2] = joint_coord[:, :, 2] * resize_z
   joint_coord[:, :, 0] = joint_coord[:, :, 0] / heatmap_shape[0] * 1024 + 128
   joint_coord[:, :, 1] = joint_coord[:, :, 1] / heatmap_shape[1] * 1024
""")

print("\n详细分析：")
print("   joint_coord[:, :, 0] → 对应width → 横坐标变换")
print("   joint_coord[:, :, 1] → 对应height → 纵坐标变换")
print("   joint_coord[:, :, 2] → 对应depth → 深度变换")

print("\n具体变换公式：")
print("   x_img = width_coord / 64 * 1024 + 128")
print("         = u / 64 * 1024 + 128")
print("         → 映射到图像横坐标 [128, 1152)")
print()
print("   y_img = height_coord / 64 * 1024")
print("         = v / 64 * 1024")
print("         → 映射到图像纵坐标 [0, 1024)")
print()
print("   depth = depth_coord * (2000mm / 64)")
print("         = d * 31.25mm")
print("         → 映射到深度 [0, 2000)mm")

print("\n" + "=" * 80)
print("🧭 图像坐标系 vs 相机坐标系")
print("=" * 80)

print("\n图像坐标系 (2D):")
print("""
    x_img (横向, 像素)
    0 ----→ 1280
    |
    | y_img (纵向, 像素)
    ↓
    1024
""")

print("对应关系：")
print("   - x_img ∈ [128, 1152): 对应u (width), 横向")
print("   - y_img ∈ [0, 1024):   对应v (height), 纵向")

print("\n相机坐标系 (3D):")
print("""
    (通过鱼眼反投影得到)
    
    从 (x_img, y_img, depth) → (X_cam, Y_cam, Z_cam)
""")

print("\n" + "=" * 80)
print("🔬 测试验证：重新分析之前的例子")
print("=" * 80)

print("\n❌ 之前的错误理解:")
print("   我错误地说：")
print("   - 测试点 (u=0, v=32, d=32) → 图像左侧")
print("   - 测试点 (u=32, v=0, d=32) → 图像上方")

print("\n✅ 正确的理解:")
print("   根据代码：")
print("   - u = width_coord  → 对应x_img (横坐标)")
print("   - v = height_coord → 对应y_img (纵坐标)")

print("\n重新验证：")

print("\n【测试1】width维度=0 (u=0):")
u, v, d = 0, 32, 32
x_img = u / 64 * 1024 + 128  # = 128
y_img = v / 64 * 1024         # = 512
print(f"   (u={u}, v={v}, d={d})")
print(f"   → x_img = {x_img:.0f}, y_img = {y_img:.0f}")
print(f"   → 图像左侧（x最小），垂直居中")
print(f"   → 如果X_cam<0，说明X轴右方为正 ✅")

print("\n【测试2】height维度=0 (v=0):")
u, v, d = 32, 0, 32
x_img = u / 64 * 1024 + 128  # = 640
y_img = v / 64 * 1024         # = 0
print(f"   (u={u}, v={v}, d={d})")
print(f"   → x_img = {x_img:.0f}, y_img = {y_img:.0f}")
print(f"   → 图像上方（y最小），水平居中")
print(f"   → 如果Y_cam<0，需要理解Y轴的物理意义")

print("\n" + "=" * 80)
print("🎯 最终结论")
print("=" * 80)

print("\n维度映射链条：")
print("""
   Heatmap维度     Soft-argmax输出    图像坐标        相机坐标
   ───────────    ────────────────   ─────────      ─────────
   width (dim=4)  → u (coord[0])  → x_img (横)  →  X_cam (?)
   height(dim=3)  → v (coord[1])  → y_img (纵)  →  Y_cam (?)
   depth (dim=2)  → d (coord[2])  → depth(mm)   →  Z_cam (下)
""")

print("\n图像坐标 → 物理意义：")
print("   - x_img: 图像横向 (左0 → 右1280)")
print("   - y_img: 图像纵向 (上0 → 下1024)")
print("   - depth: 向下距离 (0 → 2000mm)")

print("\n相机坐标 → 物理意义（朝下相机）：")
print("   - X_cam: 对应图像x方向（需要测试确认左右）")
print("   - Y_cam: 对应图像y方向（需要测试确认前后）")
print("   - Z_cam: 向下距离 ✅ 已确认")

print("\n⚠️ 需要通过实际测试来确认X和Y的物理方向！")
print("=" * 80)
