# 🎯 EgoWholeMocap 坐标系统完整解析

**目的**: 理解模型的3D关节预测流程和坐标系约定，确保BEDLAM数据GT与模型期望一致

---

## 📊 完整的坐标变换流程

### Pipeline概览

```
ViT Features (768×16×16)
    ↓
Deconv上采样
    ↓
3D Heatmap (15×64×64×64) ← 在"体素空间"
    ↓
Soft-argmax提取峰值
    ↓
体素坐标 (u, v, d) ← 归一化坐标 [0-64, 0-64, 0-64]
    ↓
【步骤1】缩放到鱼眼图像空间
    ↓
鱼眼图像坐标 (x_img, y_img, depth_mm)
    ↓
【步骤2】鱼眼反投影到相机坐标系
    ↓
相机坐标系 (X_cam, Y_cam, Z_cam) ← **最终输出格式**
```

---

## 🔍 详细步骤解析

### 步骤0: Soft-argmax输出

**代码位置**: `heatmap_3d_net.py` Line 118
```python
joint_coord = soft_argmax_3d(joint_3d_heatmap)
# 输出shape: (B, 15, 3)
# 输出范围: [0, 64) for each dimension
```

**含义**: 
- `joint_coord[:, :, 0]`: u坐标 (横向), 范围 [0, 64)
- `joint_coord[:, :, 1]`: v坐标 (纵向), 范围 [0, 64)
- `joint_coord[:, :, 2]`: d坐标 (深度), 范围 [0, 64)

**重要**: 这是**归一化的体素坐标**，不是物理空间！

---

### 步骤1: 体素空间 → 鱼眼图像空间

#### 1.1 深度缩放（d → depth_mm）

**代码**: Line 122-124
```python
resize_z = self.voxel_size[2] / self.heatmap_shape[2]
# resize_z = 2000mm / 64 = 31.25 mm/voxel
joint_coord[:, :, 2] = joint_coord[:, :, 2] * resize_z
```

**配置来源**: `my_bedlam_ego_baseline.py`
```python
keypoint_head=dict(
    heatmap_shape=(64, 64, 64),  # 体素分辨率
    # voxel_size 默认 (2, 2, 2) 表示2米×2米×2米的空间
)
```

**物理含义**:
```
voxel_size[2] = 2000 mm (深度范围: 0-2米)
heatmap_shape[2] = 64 (深度离散化为64层)
resize_z = 2000/64 = 31.25 mm/voxel

示例:
  体素坐标 d=32 → 深度 = 32 × 31.25 = 1000 mm (1米)
  体素坐标 d=48 → 深度 = 48 × 31.25 = 1500 mm (1.5米)
```

**⚠️ 关键假设**: 深度范围是 **[0, 2000mm]**，即人体在相机前方0-2米范围内！

#### 1.2 横向坐标缩放（u → x_img）

**代码**: Line 126
```python
joint_coord[:, :, 0] = joint_coord[:, :, 0] / self.heatmap_shape[0] * 1024 + 128
```

**详细计算**:
```python
u_normalized = u_voxel / 64        # [0, 64) → [0, 1)
u_scaled = u_normalized * 1024     # [0, 1) → [0, 1024)
x_img = u_scaled + 128             # [0, 1024) → [128, 1152)
```

**物理含义**:
```
原始图像: 1280×1024 (包含左右黑边)
有效区域: 1024×1024 (从x=128开始)

体素坐标 u=0    → x_img = 128   (有效区域左边界)
体素坐标 u=32   → x_img = 640   (图像中心)
体素坐标 u=64   → x_img = 1152  (有效区域右边界)
```

**❗ 这揭示了重要信息**:
1. 模型假设**原始图像是1280×1024**（带黑边）
2. **有效鱼眼区域是1024×1024**（从x=128到x=1152）
3. 体素空间的64×64映射到这个1024×1024的有效区域

#### 1.3 纵向坐标缩放（v → y_img）

**代码**: Line 127
```python
joint_coord[:, :, 1] = joint_coord[:, :, 1] / self.heatmap_shape[1] * 1024
```

**详细计算**:
```python
v_normalized = v_voxel / 64        # [0, 64) → [0, 1)
y_img = v_normalized * 1024        # [0, 1) → [0, 1024)
```

**物理含义**:
```
图像高度: 1024像素

体素坐标 v=0    → y_img = 0     (图像顶部)
体素坐标 v=32   → y_img = 512   (图像中心)
体素坐标 v=64   → y_img = 1024  (图像底部)
```

**步骤1总结**:
```
输入: (u_voxel, v_voxel, d_voxel) ∈ [0, 64)³
输出: (x_img, y_img, depth_mm)
  x_img ∈ [128, 1152)    # 鱼眼图像横坐标
  y_img ∈ [0, 1024)      # 鱼眼图像纵坐标
  depth_mm ∈ [0, 2000)   # 深度（毫米）
```

---

### 步骤2: 鱼眼图像空间 → 相机坐标系

**代码**: Line 130
```python
joint_coord = self.fisheye2camera(joint_coord)
```

#### 2.1 鱼眼反投影原理

**函数**: `FishEyeCalibrated.camera2world_pytorch()`

**核心算法**（Scaramuzza多项式模型）:
```python
def camera2world_pytorch(self, point, depth):
    # point: (N, 2) - (x_img, y_img)
    # depth: (N,) - depth_mm
    
    # 步骤1: 去中心化（移动到光学中心）
    img_center = [cx, cy]  # 从calibration文件读取
    point_centered = point - img_center
    x = point_centered[:, 0]
    y = point_centered[:, 1]
    
    # 步骤2: 计算到光学中心的距离
    distance_from_center = sqrt(x² + y²)
    
    # 步骤3: 通过多项式计算z坐标（球面投影）
    z = polyval(fisheye_polynomial, distance_from_center)
    # fisheye_polynomial来自calibration文件
    
    # 步骤4: 构造3D方向向量
    point_3d = [x, y, -z]  # ⚠️ 注意z是负的！
    
    # 步骤5: 归一化为单位向量
    norm = ||point_3d||
    direction = point_3d / norm
    
    # 步骤6: 缩放到实际深度
    point_3d_final = direction * depth
    
    return point_3d_final  # (N, 3)
```

#### 2.2 坐标系定义（⭐⭐⭐ 核心）

**从代码 `point_3d = [x, y, -z]` 可以推断**:

```
相机坐标系 (Camera Coordinate System):
           
        Y
        ↑
        |    
        |   
        |_____→ X
       /
      /
     ↙ 
    Z

定义:
- X轴: 指向右方（图像横向，正方向为右）
- Y轴: 指向下方（图像纵向，正方向为下）
- Z轴: 指向相机前方（深度方向，正方向为远离相机）

原点: 相机光学中心

注意: z = -z 意味着鱼眼多项式计算出的z是负的（朝向相机后方），
      需要取反才能得到正确的前方深度
```

#### 2.3 数值示例

**假设**:
- 图像点: (x_img=640, y_img=512) - 图像中心
- 深度: depth=1000mm
- 光学中心: (cx=640, cy=512)

**计算过程**:
```python
# 步骤1: 去中心化
x_centered = 640 - 640 = 0
y_centered = 512 - 512 = 0

# 步骤2: 距离
distance = sqrt(0² + 0²) = 0

# 步骤3: 多项式（假设在中心z≈1）
z_poly = polyval([...], 0) ≈ 1.0

# 步骤4: 方向向量
direction = [0, 0, -1.0]

# 步骤5: 归一化（已经是单位向量）
direction_norm = [0, 0, -1.0]

# 步骤6: 缩放
point_3d = [0, 0, -1.0] * 1000 = [0, 0, -1000]

# 但代码中有 -z，所以最终:
point_3d_final = [0, 0, 1000]  ✓ 正确！Z正向朝前
```

---

## 🎯 模型期望的GT格式

### GT坐标系要求

**基于以上分析，模型期望的GT格式**:

```python
# GT格式: (B, 15, 3)
keypoints_3d = [
    [X_cam, Y_cam, Z_cam],  # Joint 0
    [X_cam, Y_cam, Z_cam],  # Joint 1
    ...
    [X_cam, Y_cam, Z_cam],  # Joint 14
]

# 坐标系定义:
# X_cam: 相机右方为正（单位: mm）
# Y_cam: 相机下方为正（单位: mm）
# Z_cam: 相机前方为正（单位: mm）

# 原点: 相机光学中心（不是人体的某个关节！）
```

### GT值域范围

**从模型设计推断**:
```python
# X范围: 约 [-512, 512] mm
# 理由: 图像宽1024像素，中心在512，对应现实世界约±0.5米

# Y范围: 约 [-512, 512] mm
# 理由: 图像高1024像素，中心在512，对应现实世界约±0.5米

# Z范围: [0, 2000] mm
# 理由: voxel_size[2]=2000mm明确定义了深度范围

# 典型人体:
# - 头部: X≈0, Y≈-400, Z≈800   (上方，距离相机0.8米)
# - 脖子: X≈0, Y≈-200, Z≈750   (接近中心)
# - 胯部: X≈0, Y≈200,  Z≈700   (下方)
# - 膝盖: X≈0, Y≈400,  Z≈650   (更下方)
```

### 人体朝向约定

**从Mo2Cap2关节定义**（15个身体关节）:
```
关节序列（推测）:
0: Pelvis/Hip_center
1-2: Left_hip, Right_hip
3-4: Left_knee, Right_knee
5-6: Left_ankle, Right_ankle
7-8: Left_foot, Right_foot
9: Neck
10-11: Left_shoulder, Right_shoulder
12-13: Left_elbow, Right_elbow
14-15: Left_wrist, Right_wrist
```

**坐标系对应人体方向**:
```
           ↑ -Y (头部方向)
           |
    -X ←---●---→ +X
    (左手)  人  (右手)
           |
           ↓ +Y (脚部方向)
           
           Z轴垂直纸面向外（人面向相机）
```

---

## 🔧 BEDLAM数据需要的转换

### BEDLAM原始格式（SMPLX）

**SMPLX坐标系** (通常约定):
```
        Z ↑ (上方)
          |
          |
          |_____→ X (右方)
         /
        /
       ↙
      Y (前方)

原点: Pelvis（骨盆中心）
```

### 转换步骤

**从SMPLX → 模型期望格式**:

```python
import numpy as np

def smplx_to_camera_coords(joints_smplx, camera_pose):
    """
    joints_smplx: (15, 3) SMPLX关节，格式为(X, Y, Z)
                  X右, Y前, Z上, 原点在Pelvis
    camera_pose: 相机在世界坐标系的位姿
    
    返回: (15, 3) 相机坐标系，格式为(X_cam, Y_cam, Z_cam)
             X_cam右, Y_cam下, Z_cam前, 原点在相机
    """
    
    # 步骤1: SMPLX坐标系 → 标准相机坐标系
    # SMPLX: (X右, Y前, Z上)
    # 相机: (X右, Y下, Z前)
    joints_std = joints_smplx.copy()
    joints_std[:, 1] = joints_smplx[:, 2]   # Z上 → Y下（取反在步骤2）
    joints_std[:, 2] = joints_smplx[:, 1]   # Y前 → Z前
    joints_std[:, 1] *= -1                  # 上→下需要取反
    
    # 步骤2: 世界坐标系 → 相机坐标系
    # 应用相机外参变换
    R_cam = camera_pose[:3, :3]  # 旋转矩阵
    t_cam = camera_pose[:3, 3]   # 平移向量
    
    joints_cam = (R_cam @ joints_std.T).T + t_cam
    
    # 步骤3: 将原点从Pelvis移到相机中心
    # （上一步已经完成）
    
    # 步骤4: 转换单位（米 → 毫米）
    joints_cam *= 1000
    
    return joints_cam
```

### 实际使用的简化版本

**如果BEDLAM数据已经在相机坐标系**:

```python
def prepare_bedlam_gt(joints_3d_camera_meters):
    """
    假设joints_3d已经在相机坐标系（米）
    只需要:
    1. 检查坐标轴方向
    2. 转换单位
    """
    
    joints_mm = joints_3d_camera_meters * 1000
    
    # 检查Y轴方向（如果Y向上则取反）
    # 模型期望Y向下
    if is_y_axis_upward(joints_mm):
        joints_mm[:, 1] *= -1
    
    return joints_mm
```

---

## ⚠️ 关键检查清单

### 在训练前必须验证

1. **单位检查**:
```python
# GT必须是毫米（mm），不是米（m）
assert gt_joints[:, 2].max() > 100  # Z最大值应该>100mm
```

2. **坐标轴方向检查**:
```python
# Y轴检查：头部应该比脚部Y值小（Y向下）
head_idx = 14  # 假设
foot_idx = 6
assert gt_joints[head_idx, 1] < gt_joints[foot_idx, 1]

# Z轴检查：所有关节Z应该为正（在相机前方）
assert (gt_joints[:, 2] > 0).all()
```

3. **值域检查**:
```python
# Z范围应该在[0, 2000]mm内
assert gt_joints[:, 2].max() < 2000
assert gt_joints[:, 2].min() > 0

# X, Y范围大致在[-1000, 1000]mm内
assert abs(gt_joints[:, 0]).max() < 1000
assert abs(gt_joints[:, 1]).max() < 1000
```

4. **原点检查**:
```python
# 原点应该在相机，不是Pelvis
# Pelvis的坐标应该不是(0,0,0)
pelvis_idx = 0
assert not np.allclose(gt_joints[pelvis_idx], 0)
```

---

## 📝 实际操作建议

### 1. 可视化验证脚本

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def visualize_camera_coords(joints_3d):
    """
    可视化3D关节，验证坐标系
    """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制关节
    ax.scatter(joints_3d[:, 0], joints_3d[:, 1], joints_3d[:, 2])
    
    # 绘制坐标轴（从原点=相机）
    ax.quiver(0, 0, 0, 200, 0, 0, color='r', label='X(右)')
    ax.quiver(0, 0, 0, 0, 200, 0, color='g', label='Y(下)')
    ax.quiver(0, 0, 0, 0, 0, 200, color='b', label='Z(前)')
    
    ax.set_xlabel('X (mm) - 右方')
    ax.set_ylabel('Y (mm) - 下方')
    ax.set_zlabel('Z (mm) - 前方')
    ax.set_title('相机坐标系中的人体')
    
    # 设置相同的scale
    max_range = 1000
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([0, 2000])
    
    plt.legend()
    plt.show()
```

### 2. 数据转换模板

**在你的 `MyBedlamEgoDataset` 中**:

```python
class MyBedlamEgoDataset:
    def prepare_data(self, idx):
        # 加载BEDLAM原始数据
        smplx_params = self.load_smplx(idx)
        
        # 运行SMPLX FK得到关节位置（世界坐标系）
        joints_world = self.smplx_model(smplx_params)
        
        # 提取Mo2Cap2的15个关节
        joints_15 = joints_world[self.mo2cap2_indices]
        
        # 转换到相机坐标系
        camera_pose = self.get_camera_pose(idx)
        joints_cam = self.world_to_camera(joints_15, camera_pose)
        
        # ⚠️ 关键：确保坐标系匹配模型期望
        joints_cam = self.align_to_model_convention(joints_cam)
        
        return {
            'keypoints_3d': joints_cam,  # (15, 3) mm
            ...
        }
    
    def align_to_model_convention(self, joints_cam):
        """
        确保坐标系与模型期望一致
        """
        # BEDLAM的相机坐标系可能是 (X右, Y上, Z前)
        # 模型期望 (X右, Y下, Z前)
        
        # 如果Y轴相反，取反
        joints_cam[:, 1] *= -1
        
        # 转换单位：米 → 毫米
        joints_cam *= 1000
        
        return joints_cam
```

---

## 🎓 总结

### 模型的坐标系约定

| 属性 | 值 |
|-----|-----|
| **坐标系类型** | 相机坐标系（Camera Coordinate System） |
| **原点** | 相机光学中心（**不是**人体关节） |
| **X轴** | 右方为正 |
| **Y轴** | **下方为正**（⚠️ 注意：不是通常的向上） |
| **Z轴** | 前方为正（远离相机） |
| **单位** | 毫米（mm） |
| **值域** | X,Y: ±1000mm; Z: 0-2000mm |

### BEDLAM数据需要的调整

1. ✅ **坐标系变换**: SMPLX世界坐标系 → 相机坐标系
2. ✅ **Y轴方向**: 如果Y向上，需要取反（模型期望Y向下）
3. ✅ **原点迁移**: 从Pelvis中心 → 相机中心
4. ✅ **单位转换**: 米(m) → 毫米(mm)
5. ✅ **关节选择**: SMPLX全部关节 → Mo2Cap2的15个关节

### 验证方法

```python
# 在dataset的__getitem__中添加断言
def __getitem__(self, idx):
    data = self.prepare_data(idx)
    joints = data['keypoints_3d']
    
    # 验证1: 单位（应该是mm级别）
    assert joints[:, 2].mean() > 100, "深度太小，可能单位错误"
    
    # 验证2: Y轴方向（头部<脚部）
    head_y = joints[14, 1]  # 假设14是头部
    foot_y = joints[6, 1]   # 假设6是脚
    assert head_y < foot_y, "Y轴方向错误（应该向下为正）"
    
    # 验证3: Z范围
    assert 0 < joints[:, 2].min() < joints[:, 2].max() < 2000
    
    return data
```

---

需要我详细解释某个具体部分吗？比如：
1. 如何从SMPLX输出提取Mo2Cap2的15个关节？
2. 如何计算相机外参矩阵？
3. 如何验证转换后的数据是否正确？
