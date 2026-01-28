# Equidistant Hand BBox 快速参考

## 🎯 核心概念

**Equidistant Hand BBox**: 使用修正的几何表示，确保在球面上形成近似正方形的区域

### 为什么需要修正？

**原问题**：使用径向边界(theta方向) + 经度边界(phi方向)定义bbox，在极点附近会导致球面上的形状是**梯形而非正方形**（因为经度弧长在极点附近收缩）。

**修正方案**：
1. **左右边界**：两条**平行于半径**的直线（距离半径线为±d_half像素）
   → 在球面上对应两个大圆的切割，定义经度方向的边界
2. **上下边界**：两个**同心圆**（半径为r_center ± delta_r像素）
   → 在球面上对应纬度圈，定义纬度方向的边界
3. **正方形约束**：保证像素尺寸 delta_r ≈ d_half
   → 因为在Equidistant投影中，像素距离近似等比于球面弧长

**结果**：在图像上bbox区域被「两条直线 + 两个圆弧」围成，在球面上对应近似正方形。

### Crop图像的朝向

- **上方向** = 沿半径向外（远离图像中心）
- **左右方向** = 垂直于半径
- 这样可以保持与原图朝向的较小偏离

---

## 📦 PKL新增字段速查

```python
sample = {
    # [NEW] Gender
    'gender': 'male',  # or 'female'
    
    # [NEW] 3rd View BBox归一化 (原始2560×1440)
    'bbox_3rd_norm': {
        'center_x': 0.705,  # [0, 1]
        'center_y': 0.545,  # [0, 1]
        'width': 0.355,     # [0, 1]
        'height': 0.841     # [0, 1]
    },
    'left_hand_bbox_3rd_norm': {...},   # 同上
    'right_hand_bbox_3rd_norm': {...},  # 同上
    
    # [NEW] Equidistant Hand BBox (修正版几何表示)
    'bbox_ego_left_hand_equid': {
        'theta_center': 0.463,     # rad - 中心点的极角
        'phi_center': 2.047,       # rad - 半径方向（方位角）
        'delta_theta': 0.068,      # rad - 角度尺寸 = delta_pixel / f
        'delta_pixel': 22.0,       # pixels - 像素尺寸（用于crop）
        'r_center': 151.0,         # pixels - 中心点沿半径方向的距离
        'valid': True,
        'pixel_bbox': [392, 592, 89, 112]  # [x,y,w,h] 包围盒
    },
    'bbox_ego_right_hand_equid': {...},  # 同上
    
    # [NEW] Ego Camera Pose
    'ego_camera_pose': {
        'position': [-0.109, 1.643, -0.406],
        'rotation_w2c': [[...], [...], [...]],  # 3×3
        'rotation_rotvec': [-1.537, 0.198, 0.028],
        'translation_w2c': [0.386, 0.331, 1.618]
    },
    
    # [UPDATED] Visibility (sample_ratio=1.0, dist_thresh=12px)
    'left_hand_visibility_3rd': 0.812,
    'right_hand_visibility_3rd': 0.500,
    'left_hand_visibility_ego': 0.125,
    'right_hand_visibility_ego': 0.000,
    
    # ... 其他字段保持不变
}
```

---

## 🔧 使用示例

### 1. 生成Equidistant Hand Crop（修正版）

```python
import cv2
import numpy as np

def equidistant_crop_hand(ego_img, bbox_equid, output_size=256, f=326.0):
    """
    从Equidistant手部bbox crop区域并规整化为正方形（修正版）
    
    新的几何表示：
    - 使用平行于半径的直线和同心圆定义bbox
    - 输出正方形的朝向：上 = 沿半径向外（远离图像中心）
    """
    if not bbox_equid.get('valid'):
        return None
    
    phi_c = bbox_equid['phi_center']  # 半径方向
    delta_pixel = bbox_equid.get('delta_pixel', bbox_equid['delta_theta'] * f)
    r_center = bbox_equid.get('r_center', bbox_equid['theta_center'] * f)
    
    H, W = ego_img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    
    # 半径方向和垂直方向的单位向量
    rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
    perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])
    
    # 创建输出网格
    u = np.linspace(-1, 1, output_size)
    v = np.linspace(-1, 1, output_size)
    uu, vv = np.meshgrid(u, v)
    
    # 映射到原图坐标
    # -vv: 输出图像上方对应远离中心的方向
    r_sample = r_center - vv * delta_pixel
    perp_sample = uu * delta_pixel
    
    x = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
    y = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]
    
    # 双线性插值
    crop = cv2.remap(ego_img, x.astype(np.float32), y.astype(np.float32), 
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return crop

# 使用
sample = pkl_data['data_list'][0]
ego_img = cv2.imread(sample['pov_img_path'])
left_crop = equidistant_crop_hand(ego_img, sample['bbox_ego_left_hand_equid'])
# left_crop: 256×256 RGB image，上方向为远离图像中心
```

### 2. 反归一化3rd View BBox

```python
def denormalize_bbox_3rd(bbox_norm, orig_w=2560, orig_h=1440):
    """将归一化bbox转换回像素坐标"""
    cx = bbox_norm['center_x'] * orig_w
    cy = bbox_norm['center_y'] * orig_h
    w = bbox_norm['width'] * orig_w
    h = bbox_norm['height'] * orig_h
    
    # 转换为[x, y, w, h]格式
    x = cx - w / 2
    y = cy - h / 2
    return [x, y, w, h]

# 使用
bbox_norm = sample['bbox_3rd_norm']
bbox_xywh = denormalize_bbox_3rd(bbox_norm)
```

### 3. 绘制BBox边界（修正版）

```python
def draw_equidistant_bbox(img, bbox_equid, color=(0,255,0), thickness=2, f=326.0):
    """
    在图像上绘制Equidistant手部bbox（修正版）
    
    边界由两条直线（平行于半径）和两个圆弧（同心圆）组成
    """
    if not bbox_equid.get('valid'):
        return img
    
    phi_c = bbox_equid['phi_center']  # 半径方向
    delta_pixel = bbox_equid.get('delta_pixel', bbox_equid['delta_theta'] * f)
    r_center = bbox_equid.get('r_center', bbox_equid['theta_center'] * f)
    
    H, W = img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    n = 30
    
    rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
    perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])
    
    # 内侧圆弧 (r = r_center - delta_pixel)
    r_inner = r_center - delta_pixel
    if r_inner > 0:
        for i in range(n-1):
            t1 = (i / (n-1)) * 2 - 1
            t2 = ((i+1) / (n-1)) * 2 - 1
            u1 = cx + r_inner * rad_dir[0] + t1 * delta_pixel * perp_dir[0]
            v1 = cy + r_inner * rad_dir[1] + t1 * delta_pixel * perp_dir[1]
            u2 = cx + r_inner * rad_dir[0] + t2 * delta_pixel * perp_dir[0]
            v2 = cy + r_inner * rad_dir[1] + t2 * delta_pixel * perp_dir[1]
            cv2.line(img, (int(u1), int(v1)), (int(u2), int(v2)), color, thickness)
    
    # 外侧圆弧 (r = r_center + delta_pixel)
    r_outer = r_center + delta_pixel
    for i in range(n-1):
        t1 = (i / (n-1)) * 2 - 1
        t2 = ((i+1) / (n-1)) * 2 - 1
        u1 = cx + r_outer * rad_dir[0] + t1 * delta_pixel * perp_dir[0]
        v1 = cy + r_outer * rad_dir[1] + t1 * delta_pixel * perp_dir[1]
        u2 = cx + r_outer * rad_dir[0] + t2 * delta_pixel * perp_dir[0]
        v2 = cy + r_outer * rad_dir[1] + t2 * delta_pixel * perp_dir[1]
        cv2.line(img, (int(u1), int(v1)), (int(u2), int(v2)), color, thickness)
    
    # 左右直线（平行于半径）
    for d in [-delta_pixel, delta_pixel]:
        for i in range(n-1):
            t1 = (i / (n-1)) * 2 - 1
            t2 = ((i+1) / (n-1)) * 2 - 1
            r1 = r_center + t1 * delta_pixel
            r2 = r_center + t2 * delta_pixel
            if r1 > 0 and r2 > 0:
                u1 = cx + r1 * rad_dir[0] + d * perp_dir[0]
                v1 = cy + r1 * rad_dir[1] + d * perp_dir[1]
                u2 = cx + r2 * rad_dir[0] + d * perp_dir[0]
                v2 = cy + r2 * rad_dir[1] + d * perp_dir[1]
                cv2.line(img, (int(u1), int(v1)), (int(u2), int(v2)), color, thickness)
    
    return img
```

### 4. Dataset/Dataloader中使用

```python
class BEDLAMDualDataset(Dataset):
    def __getitem__(self, idx):
        sample = self.data_list[idx]
        
        # 加载图像
        ego_img = cv2.imread(sample['pov_img_path'])
        
        # 提取手部crop (Equidistant - 修正版)
        left_crop = equidistant_crop_hand(
            ego_img, 
            sample['bbox_ego_left_hand_equid'],
            output_size=256
        )
        right_crop = equidistant_crop_hand(
            ego_img,
            sample['bbox_ego_right_hand_equid'],
            output_size=256
        )
        
        # 归一化bbox (3rd view)
        bbox_norm = sample['bbox_3rd_norm']
        bbox_center = np.array([bbox_norm['center_x'], bbox_norm['center_y']])
        bbox_size = np.array([bbox_norm['width'], bbox_norm['height']])
        
        # Visibility
        visibility = {
            'left_ego': sample['left_hand_visibility_ego'],
            'right_ego': sample['right_hand_visibility_ego'],
            'left_3rd': sample['left_hand_visibility_3rd'],
            'right_3rd': sample['right_hand_visibility_3rd']
        }
        
        # Gender (可用于conditioning)
        gender = sample['gender']  # 'male' or 'female'

        
        return {
            'left_hand_crop': left_crop,
            'right_hand_crop': right_crop,
            'bbox_center': bbox_center,
            'bbox_size': bbox_size,
            'visibility': visibility,
            'gender': gender,
            # ...
        }
```

---

## 📊 Visibility参数

### 更新后的参数 (v2)

```python
compute_visibility_dense(
    joints_3d,
    img_w, img_h,
    camera_params,
    sample_ratio=1.0,      # [NEW] 100%采样 (原0.1)
    dist_thresh_2d=12.0,   # [NEW] 12px阈值 (原15.0)
    depth_thresh=0.08      # 8cm (未改)
)
```

### 参数含义

- **sample_ratio=1.0**: 采样SMPLX mesh的所有顶点进行遮挡检测
  - 优点: 更准确，不遗漏被遮挡区域
  - 缺点: 计算稍慢 (~2倍)
  
- **dist_thresh_2d=12.0**: 投影距离阈值
  - 如果mesh顶点投影距离关节点<12px，且深度更近，则判定为遮挡
  - 12px: 更严格，减少误报

- **depth_thresh=0.08**: 深度差异阈值
  - 只有深度差>8cm才判定为遮挡

---

## 🚀 运行预处理

### 测试模式 (50 samples)

```bash
bash scripts/dataset_preprocess/test_equidistant_hand_bbox.sh
```

### 生产模式 (完整数据集)

```bash
bash scripts/dataset_preprocess/run_bedlam_dual_preprocess_cropped_equidistant.sh
```

### 关键参数

```bash
python preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py \
    --pov_img_dir <ego_img_dir> \
    --third_img_dir <3rd_img_dir> \
    --smplx_dir <npz_dir> \
    --smplx_model_dir <model_dir> \
    --csv_path <csv_path> \
    --output_pkl <output.pkl> \
    --use_cropped_3rd \              # 使用预裁剪的3rd view
    --hand_bbox_ratio 1.4 \          # 手部bbox扩张
    --bbox_ratio 1.25 \              # 人体bbox扩张
    --batch_size 32 \                # GPU batch size
    --visualize \                    # 生成可视化
    --vis_output_dir <vis_dir>       # 可视化输出
```

---

## 🔍 验证和调试

### 检查PKL字段

```bash
python check_pkl_fields.py
```

### 可视化结果

```bash
# 运行可视化工具
python scripts/dataset_preprocess/visualize_equidistant_hand_bbox.py \
    --pkl datasets/bedlam_test_equidistant_hand_bbox.pkl \
    --pov_img_dir <ego_img_dir> \
    --third_img_dir <3rd_img_dir> \
    --output_dir check_equidistant \
    --num_samples 10

# 打开HTML报告
firefox check_equidistant/index.html
```

### 检查单个字段

```python
import pickle
with open('datasets/bedlam_test_equidistant_hand_bbox.pkl', 'rb') as f:
    data = pickle.load(f)

sample = data['data_list'][0]

# 检查gender
print(f"Gender: {sample['gender']}")

# 检查归一化bbox
bbox_norm = sample['bbox_3rd_norm']
print(f"BBox norm: {bbox_norm}")

# 检查Equidistant bbox
left_equid = sample['bbox_ego_left_hand_equid']
print(f"Left hand (equid):")
print(f"  theta: {left_equid['theta_center']:.3f} rad")
print(f"  phi: {left_equid['phi_center']:.3f} rad")
print(f"  delta: {left_equid['delta_theta']:.3f} rad")
print(f"  valid: {left_equid['valid']}")
```

---

## 📚 相关文档

- **完整测试报告**: `EQUIDISTANT_HAND_BBOX_TEST_REPORT.md`
- **实现细节**: `PREPROCESSING_V2_MODEL_CHANGES.md`
- **主预处理脚本**: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`
- **可视化工具**: `scripts/dataset_preprocess/visualize_equidistant_hand_bbox.py`

---

## ⚠️ 注意事项

1. **focal length**: 确保f=326.0匹配实际相机标定
2. **图像中心**: cx=cy=512 (for 1024×1024图像)
3. **原始分辨率**: 3rd view归一化基于2560×1440
4. **crop尺寸**: 默认256×256，可调整
5. **边界处理**: crop可能包含黑边（超出图像范围）

---

**快速开始**: 运行 `bash scripts/dataset_preprocess/test_equidistant_hand_bbox.sh` 测试功能
