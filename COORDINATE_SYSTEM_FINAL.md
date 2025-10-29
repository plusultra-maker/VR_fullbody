# 🎯 最终确认：EgoWholeMocap坐标系统

## ✅ 测试验证完成

使用与`heatmap_3d_net.py`完全一致的`camera2world_pytorch`方法测试。

---

## 📐 坐标系定义（已验证）

### 图像坐标系
```
    0 ─────x_img──→ 1280 (横向)
    |
    y_img
    |
    ↓
    1024 (纵向)
```

### 相机坐标系（3D）

```
相机位置：HMD头显（朝下观察）
光轴方向：垂直向下

坐标轴定义：
    X轴: 图像右方为正
         - 图像左侧(x=128) → X=-0.96
         - 图像右侧(x=1152) → X=+0.87
         
    Y轴: 图像下方为正
         - 图像上侧(y=0) → Y=-0.89
         - 图像下侧(y=1024) → Y=+0.95
         
    Z轴: 光轴方向（垂直向下）
         - Z>0: 在相机下方（正常视野）
         - Z<0: 在相机上方/后方（鱼眼超广角）
         
原点：相机光学中心
```

---

## 🔑 关键理解

### 1. depth参数的含义
```
depth ≠ Z坐标值
depth = √(X² + Y² + Z²)  # 3D欧氏距离

验证：所有测试点 depth=1.0m 时，
     norm = √(X²+Y²+Z²) = 1.0m ✓
```

### 2. Z轴的特殊性
```
鱼眼相机视野 > 180°（超广角）

测试结果：
- 图像中心 (640, 512): Z=+0.99 ✓ (在光轴正方向)
- 图像边缘/角落:      Z<0    ✗ (在光轴反方向)

原因：鱼眼畸变使得边缘区域看到'后方'的内容
```

### 3. 坐标映射规律
```
图像坐标          →    相机坐标

x_img ↑ (向右)    →    X_cam ↑ (正方向)
y_img ↑ (向下)    →    Y_cam ↑ (正方向)
depth (固定)      →    Z_cam 取决于图像位置
```

---

## 🎯 BEDLAM GT数据要求

### 格式
```python
keypoints_3d: np.ndarray  # shape: (15, 3)
# 每行: [X, Y, Z]
# 单位: 米(m)
```

### 坐标系
```python
# 相机坐标系（非世界坐标系！）
X: 人体左右方向（右为正）
Y: 对应图像纵向（图像下方为正）
Z: 光轴方向（向下为正）
```

### 验证方法
```python
import numpy as np

# 验证1: 3D距离范围
distance = np.sqrt(gt_joints[:, 0]**2 + 
                   gt_joints[:, 1]**2 + 
                   gt_joints[:, 2]**2)
assert 0.3 < distance.min() < distance.max() < 2.0, \
    "关节距离应在0.3-2.0米范围内"

# 验证2: 大部分关节在相机下方（Z>0）
# 注意：由于鱼眼超广角，边缘姿态可能Z<0
z_positive_ratio = (gt_joints[:, 2] > 0).sum() / len(gt_joints)
assert z_positive_ratio > 0.5, \
    f"至少50%关节应在相机下方(Z>0)，当前{z_positive_ratio:.1%}"

# 验证3: X和Y范围（根据图像尺寸）
# 对于1024×1024有效区域，约±1米
assert abs(gt_joints[:, 0]).max() < 1.5, "X坐标过大"
assert abs(gt_joints[:, 1]).max() < 1.5, "Y坐标过大"

# 验证4: 单位应该是米
assert distance.mean() > 0.1, \
    "平均距离太小，可能单位错误（应该是米不是毫米）"
```

---

## ⚠️ 重要注意事项

### 1. **depth ≠ Z坐标**
```
常见误解：depth就是Z值
正确理解：depth是3D欧氏距离

影响：不能用 Z ∈ [0, 2]m 来限制范围
应该用：√(X²+Y²+Z²) ∈ [0, 2]m
```

### 2. **Z可以为负**
```
原因：鱼眼相机视野>180°
结果：边缘区域可能看到'后方'，导致Z<0

这是正常的！不要强制要求所有Z>0
```

### 3. **Y轴不是前后方向**
```
朝下相机的特殊性：
- Y轴对应图像纵向
- 图像上下 ≈ 观察对象的某个方向（取决于对象姿态）
- 不能简单理解为"前后"

建议：只关注坐标系数学定义，不要过度解读物理意义
```

---

## 📊 测试数据汇总

| 图像位置 | x_img | y_img | X_cam | Y_cam | Z_cam | norm |
|---------|-------|-------|-------|-------|-------|------|
| 中心 | 640 | 512 | +0.09 | -0.05 | +0.99 | 1.00 |
| 左边缘 | 128 | 512 | -0.96 | -0.03 | -0.26 | 1.00 |
| 右边缘 | 1152 | 512 | +0.87 | -0.03 | -0.49 | 1.00 |
| 上边缘 | 640 | 0 | +0.04 | -0.89 | -0.45 | 1.00 |
| 下边缘 | 640 | 1024 | +0.05 | +0.95 | -0.31 | 1.00 |

**观察**：
- ✅ X: 左负右正
- ✅ Y: 上负下正  
- ✅ norm恒为1.0m
- ⚠️ 只有中心点Z>0，其他都Z<0

---

## 🔧 代码实现要点

### heatmap_3d_net.py的流程
```python
# Line 121-127
resize_z = voxel_size[2] / heatmap_shape[2]  # = 2/64 = 0.03125
joint_coord[:, :, 2] = joint_coord[:, :, 2] * resize_z  # d → depth(m)
joint_coord[:, :, 0] = joint_coord[:, :, 0] / 64 * 1024 + 128  # u → x_img
joint_coord[:, :, 1] = joint_coord[:, :, 1] / 64 * 1024  # v → y_img

# Line 130
joint_coord = self.fisheye2camera(joint_coord)  # (x,y,depth) → (X,Y,Z)
```

### camera2world_pytorch的核心
```python
# FishEyeCalibrated.py Line 69-74
point_centered = point - img_center  # 去中心化
distance = sqrt(x² + y²)  # 到光学中心的距离
z = polyval(fisheye_polynomial, distance)  # 多项式计算
point_3d = [x, y, -z]  # 构造方向向量
point_3d = point_3d / norm * depth  # 缩放到指定距离
```

---

## ✅ 最终结论

1. **坐标系定义清楚**：X右Y下Z光轴
2. **depth含义明确**：3D欧氏距离，非Z值
3. **Z可为负**：鱼眼超广角特性，正常现象
4. **映射关系验证**：测试结果与代码完全一致
5. **GT数据格式**：(X,Y,Z)米，相机坐标系

**可以开始训练了！**
