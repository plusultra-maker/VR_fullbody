# Equidistant Hand Crop 几何逻辑修正

## 📅 日期: 2025-01-24

## 🎯 问题

初版的 Equidistant Hand Crop 实现使用了错误的几何映射逻辑，导致裁剪的手部图像方向错误或形变。

## ❌ 错误的实现（初版）

```python
# 错误：简单地在角度空间创建正方形网格
theta_out = theta_center + delta_theta * v_norm  # v: radial
phi_out = phi_center + delta_theta * u_norm      # u: tangential

# 转换到像素坐标
r = f * theta_out
x = cx + r * np.cos(phi_out)
y = cy + r * np.sin(phi_out)
```

**问题**：
1. 假设 bbox 是球面正方形（delta_theta × delta_theta）
2. 在角度空间而非像素空间计算
3. 没有正确处理半径方向的朝向

## ✅ 正确的实现（修正后）

### BBox 几何定义

Equidistant BBox **不是**简单的球面正方形，而是：
- **两条平行于半径的直线** + **两个同心圆**围成的区域
- 使用**像素空间的尺寸**而非角度空间

```
        图像中心 (cx, cy)
             ●
            /│\
           / │ \
          /  │  \
         /   │r  \
        /    │    \
       /   手部中心  \
      /      ●      \
     /   ┌─────┐    \
    /    │ Hand│     \
   /     │ BBox│      \
  /      └─────┘       \
 /                      \
```

**关键参数**：
- `theta_center, phi_center`: 手部中心在球面坐标系的位置
- `delta_pixel_radial`: 径向尺寸（像素）
- `delta_pixel_perp`: 垂直于半径方向的尺寸（像素）
- `r_center`: 手部中心到图像中心的距离（像素）

### 朝向规则

**⭐⭐⭐ 关键**：输出 crop 图像的朝向定义

- **Up 方向** = 沿半径向外（远离图像中心）
  - 对应球面坐标的 theta 增大方向
  - 在 fisheye 图像中，这是从中心指向边缘的方向

- **Left/Right 方向** = 垂直于半径方向
  - 沿着同心圆的切线方向

### 核心映射算法

```python
def _crop_hand_equidistant(img, bbox_equid, equidistant_cfg, output_size=128):
    """
    从 equidistant 图像中裁剪手部区域
    
    Args:
        img: (H, W, 3) 输入 ego 图像
        bbox_equid: (7,) [theta_c, phi_c, delta_theta, 
                         delta_pixel_radial, delta_pixel_perp, 
                         r_center, cos_theta]
        equidistant_cfg: dict with focal_length, center_x, center_y
        output_size: 输出图像大小
    """
    # 1. 提取参数
    theta_c = bbox_equid[0]
    phi_c = bbox_equid[1]  # 半径方向的角度
    delta_pixel_radial = bbox_equid[3]  # 径向尺寸（像素）
    delta_pixel_perp = bbox_equid[4]    # 横向尺寸（像素）
    r_center = bbox_equid[5]            # 中心距离（像素）
    
    cx = equidistant_cfg['center_x']
    cy = equidistant_cfg['center_y']
    
    # 2. 计算半径方向和垂直方向的单位向量
    rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])      # 沿半径
    perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])    # 垂直于半径
    
    # 3. 创建输出图像的采样网格
    # u_out: x轴（列），从-1到1，对应垂直于半径方向
    # v_out: y轴（行），从-1到1，对应沿半径方向
    u_out = np.linspace(-1, 1, output_size)
    v_out = np.linspace(-1, 1, output_size)
    uu, vv = np.meshgrid(u_out, v_out)
    
    # 4. ⭐ 关键映射公式
    # 沿半径方向的偏移：-vv * delta_pixel_radial
    #   负号确保：输出图像上方（vv < 0）对应远离中心（r增大）
    # 垂直方向的偏移：uu * delta_pixel_perp
    r_sample = r_center - vv * delta_pixel_radial
    perp_sample = uu * delta_pixel_perp
    
    # 5. 计算原图像素坐标
    x_sample = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
    y_sample = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]
    
    # 6. 使用 cv2.remap 进行双线性插值
    map_x = x_sample.astype(np.float32)
    map_y = y_sample.astype(np.float32)
    
    cropped = cv2.remap(img, map_x, map_y, 
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0, 0, 0))
    
    return cropped
```

### 关键点解释

#### 1. 为什么使用负号？

```python
r_sample = r_center - vv * delta_pixel_radial
                    ↑
                  负号
```

- `vv` 的范围是 [-1, 1]
  - `vv = -1`: 输出图像的**上边缘**
  - `vv = 0`: 输出图像的**中心**
  - `vv = +1`: 输出图像的**下边缘**

- 我们希望：
  - 输出图像**上边缘** → 原图中**离中心更远**的位置（r 更大）
  - 输出图像**下边缘** → 原图中**离中心更近**的位置（r 更小）

- 因此：
  - `vv = -1` → `r_sample = r_center + delta_pixel_radial` ✓ (远离中心)
  - `vv = +1` → `r_sample = r_center - delta_pixel_radial` ✓ (靠近中心)

#### 2. 为什么使用像素尺寸而非角度？

在 equidistant 投影中，`r = f * theta`，但：
- 同样的 `delta_theta` 在不同的 `theta` 位置对应不同的**像素尺寸**
- 在图像边缘（theta 大），`delta_theta` 对应更多像素
- 在图像中心（theta 小），`delta_theta` 对应更少像素

因此，使用**像素空间的尺寸**更直观和准确：
- `delta_pixel_radial`: 直接在像素空间测量的径向长度
- `delta_pixel_perp`: 直接在像素空间测量的切线长度

#### 3. 单位向量的作用

```python
rad_dir = [cos(phi_c), sin(phi_c)]      # 从中心指向手部的方向
perp_dir = [-sin(phi_c), cos(phi_c)]    # 垂直于半径（逆时针旋转90°）
```

这两个单位向量定义了局部坐标系：
- `rad_dir`: 沿半径方向（从中心向外）
- `perp_dir`: 垂直于半径方向（切线方向）

## 📊 可视化验证

修正后的实现已通过可视化验证：

```bash
python scripts/visualize_equidistant_hand_crop.py
# 输出: data/bedlam_dual/vis_equidistant_hand_crop_debug/index.html
```

**检查要点**：
- ✅ 手部 crop 应该正面朝上（手指向上）
- ✅ 手掌应该在 crop 的下半部分
- ✅ 手指应该在 crop 的上半部分
- ✅ 左右手的方向应该自然（拇指方向正确）
- ✅ 没有明显的形变或拉伸

## 📝 修改的文件

### 1. mmpose/datasets/pipelines/hand_transforms.py
- `CropHandImagesEquidistant._crop_hand_equidistant()`
- 修正了映射公式和朝向逻辑

### 2. scripts/visualize_equidistant_hand_crop.py
- `equidistant_crop_hand()`
- 同步修正了可视化脚本的实现

## 🔗 参考

- 预处理脚本: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`
  - `compute_equidistant_hand_bbox()` 函数中的 bbox 定义
  - 与 model 端的 crop 逻辑保持一致

## ✅ 验证清单

- [x] Pipeline 中的 `CropHandImagesEquidistant` 实现正确
- [x] 可视化脚本实现正确
- [x] 朝向规则正确（Up = 远离中心）
- [x] 使用像素空间尺寸而非角度
- [x] 单位向量计算正确
- [x] 映射公式的负号正确
- [x] 可视化结果验证通过
