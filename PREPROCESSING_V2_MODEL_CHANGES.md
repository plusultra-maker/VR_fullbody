# 预处理V2更新 & 模型适配指南

## 概述

本文档记录了预处理脚本 `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 的V2更新，以及后续模型需要进行的对应修改。

**更新日期**: 2026-01-23

---

## 1. 预处理脚本更新总结

### 1.1 文件格式支持

**修改**: 现在同时支持 `.png` 和 `.jpg` 格式
- `parse_filename()` 函数更新，可解析两种扩展名
- Ego view图片路径已改为equidistant版本（jpg格式）
- 3rd view crop图片也转换为jpg格式

### 1.2 新增字段

| 字段名 | 类型 | 说明 |
|--------|------|------|
| `gender` | str | 'male' 或 'female'，从NPZ读取 |
| `bbox_3rd_norm` | dict | 归一化的human bbox (2560x1440) |
| `left_hand_bbox_3rd` | (4,) | 左手bbox像素坐标 (原图) |
| `right_hand_bbox_3rd` | (4,) | 右手bbox像素坐标 (原图) |
| `left_hand_bbox_3rd_norm` | dict | 归一化的左手bbox |
| `right_hand_bbox_3rd_norm` | dict | 归一化的右手bbox |
| `bbox_ego_left_hand_equid` | dict | Ego左手Equidistant球面bbox |
| `bbox_ego_right_hand_equid` | dict | Ego右手Equidistant球面bbox |
| `ego_camera_pose` | dict | Ego相机位姿GT |

### 1.3 归一化BBox格式

```python
{
    'center_x': float,  # 归一化的中心x (0-1)
    'center_y': float,  # 归一化的中心y (0-1)  
    'width': float,     # 归一化的宽度 (0-1)
    'height': float,    # 归一化的高度 (0-1)
}
```

**原图分辨率**: 3rd view原图是 2560x1440

### 1.4 Equidistant Hand BBox格式 (球面坐标)

```python
{
    'theta_center': float,   # 中心theta（与光轴夹角，弧度）
    'phi_center': float,     # 中心phi（方位角，弧度）
    'delta_theta': float,    # 半角范围（球面正方形边长的一半）
    'valid': bool,           # 是否有效
    'pixel_bbox': [x, y, w, h],  # 用于可视化的近似像素bbox
}
```

**核心设计**:
- `delta_theta = delta_phi` 保证在球面上是正方形
- 基于Equidistant投影: `r = f * theta`
- 焦距 `f = 326.0`

### 1.5 Ego Camera Pose格式

```python
{
    'position': (3,),           # SMPLX坐标系下的相机位置
    'rotation_w2c': (3, 3),     # World to Camera旋转矩阵
    'rotation_rotvec': (3,),    # 轴角表示
    'translation_w2c': (3,),    # World to Camera平移
}
```

### 1.6 可见性计算更新

- 像素圈范围从 10px 增大到 **15px**
- 舍弃阈值建议设为 **0.25**（在model端实现）

---

## 2. 模型需要的修改

### 2.1 数据加载器 (DataLoader / Pipeline)

#### 2.1.1 读取新字段

```python
# 读取gender用于选择SMPLX模型
gender = sample['gender']

# 读取归一化的bbox用于位置embedding
bbox_3rd_norm = sample['bbox_3rd_norm']
left_hand_bbox_3rd_norm = sample['left_hand_bbox_3rd_norm']
right_hand_bbox_3rd_norm = sample['right_hand_bbox_3rd_norm']

# 读取Ego hand bbox (Equidistant)
bbox_ego_left_hand_equid = sample['bbox_ego_left_hand_equid']
bbox_ego_right_hand_equid = sample['bbox_ego_right_hand_equid']

# 读取Ego camera pose
ego_camera_pose = sample['ego_camera_pose']
```

#### 2.1.2 基于可见性舍弃样本

```python
# 舍弃可见性低于0.25的手部数据
VIS_THRESHOLD = 0.25

if sample['left_hand_visibility_ego'] < VIS_THRESHOLD:
    # 舍弃该样本的左手数据，或将左手loss mask设为0
    left_hand_valid = False
    
if sample['right_hand_visibility_ego'] < VIS_THRESHOLD:
    right_hand_valid = False
```

### 2.2 Ego Hand Crop实现 (Equidistant)

#### 2.2.1 从theta/phi crop区域

```python
def equidistant_crop_hand(ego_img, bbox_equid, output_size=256, f=326.0):
    """
    基于Equidistant球面坐标crop手部区域
    
    Args:
        ego_img: (H, W, 3) 原始ego图像 (1024x1024)
        bbox_equid: dict with theta_center, phi_center, delta_theta
        output_size: 输出正方形尺寸
        f: Equidistant焦距
    
    Returns:
        cropped: (output_size, output_size, 3) 规整化的正方形crop
    """
    if bbox_equid is None or not bbox_equid['valid']:
        return None
    
    theta_c = bbox_equid['theta_center']
    phi_c = bbox_equid['phi_center']
    delta = bbox_equid['delta_theta']
    
    H, W = ego_img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    
    # 创建输出图像的采样网格
    # 每个输出像素对应球面上的一个位置
    u_out = np.linspace(-1, 1, output_size)
    v_out = np.linspace(-1, 1, output_size)
    uu, vv = np.meshgrid(u_out, v_out)
    
    # 映射到theta/phi范围
    # uu, vv ∈ [-1, 1] -> theta, phi ∈ [theta_c-delta, theta_c+delta]
    theta_sample = theta_c + uu * delta  # 径向
    phi_sample = phi_c + vv * delta      # 切向
    
    # 转换回像素坐标
    r_sample = f * theta_sample
    x_sample = cx + r_sample * np.cos(phi_sample)
    y_sample = cy + r_sample * np.sin(phi_sample)
    
    # 使用cv2.remap进行双线性插值
    map_x = x_sample.astype(np.float32)
    map_y = y_sample.astype(np.float32)
    
    cropped = cv2.remap(ego_img, map_x, map_y, cv2.INTER_LINEAR, 
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    return cropped
```

#### 2.2.2 反向映射（从crop坐标到原图坐标）

```python
def crop_to_original_coords(crop_xy, bbox_equid, output_size=256, f=326.0, img_w=1024, img_h=1024):
    """
    将crop图像中的坐标映射回原始ego图像坐标
    
    用于将crop上的预测结果（如关节位置）映射回原图
    """
    theta_c = bbox_equid['theta_center']
    phi_c = bbox_equid['phi_center']
    delta = bbox_equid['delta_theta']
    
    cx, cy = img_w / 2.0, img_h / 2.0
    
    # crop坐标归一化到[-1, 1]
    u_norm = (crop_xy[:, 0] / output_size) * 2 - 1
    v_norm = (crop_xy[:, 1] / output_size) * 2 - 1
    
    # 映射到theta/phi
    theta = theta_c + u_norm * delta
    phi = phi_c + v_norm * delta
    
    # 转换回像素坐标
    r = f * theta
    x_orig = cx + r * np.cos(phi)
    y_orig = cy + r * np.sin(phi)
    
    return np.stack([x_orig, y_orig], axis=1)
```

### 2.3 BBox Embedding

#### 2.3.1 归一化BBox的MLP Embedding

```python
class BBoxEmbedding(nn.Module):
    """将归一化的bbox embedding成token"""
    
    def __init__(self, embed_dim=256):
        super().__init__()
        # 输入: [center_x, center_y, width, height]
        self.mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
        )
    
    def forward(self, bbox_norm_dict):
        """
        Args:
            bbox_norm_dict: dict with center_x, center_y, width, height
        """
        if bbox_norm_dict is None:
            return torch.zeros(1, self.mlp[-1].out_features)
        
        bbox_vec = torch.tensor([
            bbox_norm_dict['center_x'],
            bbox_norm_dict['center_y'],
            bbox_norm_dict['width'],
            bbox_norm_dict['height'],
        ], dtype=torch.float32)
        
        return self.mlp(bbox_vec)
```

#### 2.3.2 Equidistant Hand BBox的MLP Embedding

```python
class EquidistantBBoxEmbedding(nn.Module):
    """将Equidistant球面bbox embedding成token"""
    
    def __init__(self, embed_dim=256):
        super().__init__()
        # 输入: [theta_center, phi_center, delta_theta]
        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
        )
    
    def forward(self, bbox_equid_dict):
        if bbox_equid_dict is None or not bbox_equid_dict.get('valid', False):
            return torch.zeros(1, self.mlp[-1].out_features)
        
        bbox_vec = torch.tensor([
            bbox_equid_dict['theta_center'],
            bbox_equid_dict['phi_center'],
            bbox_equid_dict['delta_theta'],
        ], dtype=torch.float32)
        
        return self.mlp(bbox_vec)
```

### 2.4 Neck Input Concatenation

```python
# 在各自的neck中concat bbox embedding

# 3rd view neck
bbox_3rd_embed = self.bbox_3rd_embedding(sample['bbox_3rd_norm'])
left_hand_3rd_embed = self.bbox_hand_embedding(sample['left_hand_bbox_3rd_norm'])
right_hand_3rd_embed = self.bbox_hand_embedding(sample['right_hand_bbox_3rd_norm'])

neck_3rd_input = torch.cat([
    img_features_3rd,
    bbox_3rd_embed,
    left_hand_3rd_embed,
    right_hand_3rd_embed,
], dim=-1)

# Ego view neck
left_hand_ego_embed = self.bbox_equid_embedding(sample['bbox_ego_left_hand_equid'])
right_hand_ego_embed = self.bbox_equid_embedding(sample['bbox_ego_right_hand_equid'])

neck_ego_input = torch.cat([
    img_features_ego,
    left_hand_ego_embed,
    right_hand_ego_embed,
], dim=-1)
```

### 2.5 使用Gender信息

```python
# 在推理时使用正确的SMPLX模型
gender = sample['gender']  # 'male' or 'female'

if gender == 'male':
    smplx_model = self.smplx_male
else:
    smplx_model = self.smplx_female

# Forward Kinematics
joints_3d = smplx_model(
    body_pose=predicted_body_pose,
    betas=predicted_betas,
    ...
)
```

### 2.6 使用Ego Camera Pose

```python
# 可以用于以下目的：
# 1. 验证预测的joints是否与GT一致
# 2. 作为辅助监督信号
# 3. 自监督学习中的几何约束

ego_cam_pos = sample['ego_camera_pose']['position']  # (3,)
ego_R_w2c = sample['ego_camera_pose']['rotation_w2c']  # (3, 3)
ego_T_w2c = sample['ego_camera_pose']['translation_w2c']  # (3,)

# 例如：验证Ego 2D投影
# joints_cam = joints_3d @ R_w2c.T + T_w2c
# joints_2d_proj = project_fisheye(joints_cam)
# loss_2d = compute_loss(joints_2d_proj, sample['joints_2d_ego'])
```

---

## 3. 实现检查清单

### 3.1 预处理脚本 ✅
- [x] 支持jpg和png格式
- [x] 存储gender
- [x] 实现Equidistant hand bbox (theta/phi)
- [x] 归一化3rd view human bbox
- [x] 归一化3rd view hand bbox (原图坐标)
- [x] 增大visibility像素圈到15px
- [x] 存储ego camera pose

### 3.2 模型端 (待实现)
- [ ] 更新DataLoader读取新字段
- [ ] 实现可见性过滤 (threshold=0.25)
- [ ] 实现Equidistant hand crop函数
- [ ] 实现BBox MLP Embedding
- [ ] 更新Neck输入concat
- [ ] 使用gender选择SMPLX模型
- [ ] 可选：使用ego camera pose作为辅助信号

---

## 4. 测试建议

### 4.1 验证预处理输出

```python
import pickle

with open('data/bedlam_dual/annotations/xxx.pkl', 'rb') as f:
    data = pickle.load(f)

sample = data['data_list'][0]

# 检查新字段
assert 'gender' in sample
assert 'bbox_3rd_norm' in sample
assert 'bbox_ego_left_hand_equid' in sample
assert 'ego_camera_pose' in sample

# 检查格式
print(f"Gender: {sample['gender']}")
print(f"BBox 3rd Norm: {sample['bbox_3rd_norm']}")
print(f"Ego Left Hand Equid: {sample['bbox_ego_left_hand_equid']}")
print(f"Ego Camera Position: {sample['ego_camera_pose']['position']}")
```

### 4.2 可视化Equidistant Crop

```python
import cv2
import numpy as np

# 加载ego图像
ego_img = cv2.imread('path/to/ego.jpg')

# 使用equidistant_crop_hand函数
cropped = equidistant_crop_hand(
    ego_img, 
    sample['bbox_ego_left_hand_equid'],
    output_size=256
)

cv2.imwrite('debug_crop.jpg', cropped)
```

---

## 5. 参考文件

- 预处理脚本: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`
- Equidistant投影验证: `EQUIDISTANT_PROJECTION_VERIFICATION.md`
- 坐标系定义: `COORDINATE_SYSTEM_FINAL.md`
