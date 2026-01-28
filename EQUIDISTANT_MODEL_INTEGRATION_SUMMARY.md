# Equidistant Model Integration Summary

本文档总结了为支持新的 Equidistant 预处理数据格式所做的所有更改。

## 📅 日期: 2025-01-23

## 🎯 目标

根据 TODO_list.md 1.23 的要求，更新 model 端以适配新的预处理脚本 `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 输出的数据格式。

## ✅ 已完成的更改

### 1. Config 文件

**文件**: [bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py](configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py)

- 新建 config 文件，基于 `bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped.py`
- 使用新的 Dataset 类型: `BedlamDualViewHandEquidistantDataset`
- 使用新的 Detector 类型: `DualViewJointPoseWithHandEquidistant`
- 使用新的 Head 类型: `BodyJointNetWithIKNetGender`
- 添加 Equidistant 配置参数
- 更新 Pipeline 使用 `CropHandImagesEquidistant` 和 `CollectDualWithHandEquidistant`
- 添加 `bbox_embedding_cfg` 配置
- 设置 `visibility_threshold=0.25`

### 2. Dataset

**文件**: [bedlam_dual_view_hand_equidistant_dataset.py](mmpose/datasets/datasets/egocentric/bedlam_dual_view_hand_equidistant_dataset.py)

新增 Dataset 类支持读取以下新字段:
- `gender`: 性别 → one-hot 编码 `[male, female]`
- `bbox_3rd_norm`: 3rd 视角人体 BBox (4D: center_x, center_y, width, height)
- `left_hand_bbox_3rd_norm`, `right_hand_bbox_3rd_norm`: 3rd 视角手部 BBox (4D)
- `bbox_ego_left_hand_equid`, `bbox_ego_right_hand_equid`: Equidistant 手部 BBox (7D)
- `ego_camera_pose`: Ego 相机位姿（用于未来 2D 重投影 loss）

**注册**: 已在 `mmpose/datasets/datasets/egocentric/__init__.py` 中注册

### 3. Pipeline Transforms

**文件**: [hand_transforms.py](mmpose/datasets/pipelines/hand_transforms.py)

新增两个 Pipeline 类:

#### CropHandImagesEquidistant

**⭐⭐⭐ 关键修正（2025-01-24）**：Equidistant Crop 几何逻辑

之前的实现使用了错误的映射逻辑，已修正为与预处理脚本一致的几何定义。

**📖 详细文档**: [EQUIDISTANT_CROP_GEOMETRY_FIX.md](EQUIDISTANT_CROP_GEOMETRY_FIX.md)

**核心要点**：

**BBox 定义**：
- **不是**简单的球面正方形（delta_theta × delta_theta）
- **而是**：两条平行于半径的直线 + 两个同心圆围成的区域
- 使用**像素空间**的尺寸（`delta_pixel_radial`, `delta_pixel_perp`）而非角度空间

**朝向规则**：
- **Up 方向** = 沿半径向外（远离图像中心，对应 theta 增大）
- **Left/Right 方向** = 垂直于半径方向

**核心映射公式**（修正后）：
```python
# 半径方向和垂直方向的单位向量
rad_dir = np.array([np.cos(phi_c), np.sin(phi_c)])
perp_dir = np.array([-np.sin(phi_c), np.cos(phi_c)])

# 创建输出图像的采样网格
u_out = np.linspace(-1, 1, output_size)  # 横向（垂直于半径）
v_out = np.linspace(-1, 1, output_size)  # 纵向（沿半径）
uu, vv = np.meshgrid(u_out, v_out)

# ⭐ 关键映射（注意负号）
r_sample = r_center - vv * delta_pixel_radial  # 负号使输出图像上方对应远离中心
perp_sample = uu * delta_pixel_perp

# 计算原图像素坐标
x_sample = cx + r_sample * rad_dir[0] + perp_sample * perp_dir[0]
y_sample = cy + r_sample * rad_dir[1] + perp_sample * perp_dir[1]

# 使用 cv2.remap 进行双线性插值
cropped = cv2.remap(img, x_sample, y_sample, cv2.INTER_LINEAR)
```

**参数说明**：
- `equidistant_cfg`: Equidistant 配置 
  - `focal_length`: 326.0
  - `center_x`, `center_y`: 512.0, 512.0
  - `image_width`, `image_height`: 1024, 1024
- `use_equidistant_for_ego`: 是否对 ego 视角使用 equidistant crop
- `hand_img_size`: 输出 crop 大小（默认 128×128）

**Fallback 机制**：
- 如果 equidistant bbox 无效，自动回退到标准的像素 bbox crop

#### CollectDualWithHandEquidistant
- 扩展 Collector 支持新字段
- 处理 gender (one-hot)、bbox (4D/7D arrays)、ego_camera_pose (dict)

### 4. Detector

**文件**: [dual_view_joint_pose_with_hand_equidistant.py](mmpose/models/detectors/dual_view_joint_pose_with_hand_equidistant.py)

新增 Detector 类扩展 `DualViewJointPoseWithHand`:

#### BBox Embedding Modules
- `BBoxEmbedding`: MLP 将 bbox 坐标映射到 embedding 空间 (4D/7D → 768)
- 5 个 BBox Embedding 模块:
  - `bbox_3rd_human_embed`: 3rd 人体 BBox (4D → 768)
  - `bbox_3rd_left_hand_embed`, `bbox_3rd_right_hand_embed`: 3rd 手部 BBox
  - `bbox_equid_left_hand_embed`, `bbox_equid_right_hand_embed`: Equidistant 手部 BBox (7D → 768)

#### Projection Layers
- `body_bbox_proj`: body_token + bbox_3rd_human → fused (768*2 → 768)
- `left_hand_bbox_proj`, `right_hand_bbox_proj`: hand_token + bbox_3rd + bbox_equid → fused (768*3 → 768)

#### Visibility Masking
- 计算 visibility mask: `(max(ego_vis, 3rd_vis) >= 0.25).float()`
- 传递 mask 到 head 的 `get_loss()` 进行 loss 加权

**注册**: 已在 `mmpose/models/detectors/__init__.py` 中注册

### 5. Head

**文件**: [body_joint_net_with_IKNet_gender.py](mmpose/models/heads/body_joint_net_with_IKNet_gender.py)

新增 Head 类扩展 `BodyJointNetWithIKNet`:

#### Gender Support
- `forward()` 接受 `gender` 参数并传递给 `prepare_iknet_input()`
- IKNet 输入包含 gender encoding: body (99D = 10+87+2), hand (60D = 10+48+2)

#### Visibility Masking in Loss
- `get_loss()` 接受 `left_hand_mask`, `right_hand_mask` 参数
- 手部 joint loss 和 IK loss 使用 per-sample 加权:
  ```python
  masked_loss = (loss_per_sample * mask).sum() / mask.sum()
  ```

**注册**: 已在 `mmpose/models/heads/__init__.py` 中注册

---

## 📊 数据流示意图

```
PKL File (from preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py)
    │
    ▼
BedlamDualViewHandEquidistantDataset.prepare_data()
    │  ├── gender → one-hot (2,)
    │  ├── bbox_3rd_norm → (4,)
    │  ├── left/right_hand_bbox_3rd_norm → (4,)
    │  ├── bbox_ego_left/right_hand_equid → (7,)
    │  └── ego_camera_pose → dict
    │
    ▼
CropHandImagesEquidistant
    │  ├── Ego Hand: Equidistant remap crop
    │  └── 3rd Hand: Standard bbox crop
    │
    ▼
CollectDualWithHandEquidistant
    │  └── numpy → tensor conversion
    │
    ▼
DualViewJointPoseWithHandEquidistant.train_step()
    │  ├── Extract bbox, gender, visibility from data_batch
    │  │
    │  ▼ Backbone Features
    │  ├── pov_features, third_features
    │  ├── hand_ego_features, hand_third_features
    │  │
    │  ▼ BBox Embeddings
    │  ├── bbox_3rd_human_emb = BBoxEmbedding(bbox_3rd_norm)
    │  ├── bbox_3rd_hand_emb = BBoxEmbedding(hand_bbox_3rd_norm)
    │  └── bbox_equid_emb = BBoxEmbedding(bbox_equid)
    │  │
    │  ▼ Cross-View Fusion + BBox Injection
    │  ├── body_token = proj(cat[body_fused, bbox_3rd_human])
    │  └── hand_token = proj(cat[hand_fused, bbox_3rd_hand, bbox_equid])
    │  │
    │  ▼ Visibility Mask
    │  ├── left_mask = (max(ego_vis, 3rd_vis) >= 0.25)
    │  └── right_mask = (max(ego_vis, 3rd_vis) >= 0.25)
    │
    ▼
BodyJointNetWithIKNetGender.forward(fused_tokens, gender=gender)
    │  ├── Joint prediction (body 25, hand 15 each)
    │  └── IKNet: joints → rotations (with gender input)
    │
    ▼
BodyJointNetWithIKNetGender.get_loss(..., left_hand_mask, right_hand_mask)
    │  ├── Body MPJPE Loss (no mask)
    │  ├── Left Hand MPJPE Loss × left_mask
    │  ├── Right Hand MPJPE Loss × right_mask
    │  ├── IK Body Loss (no mask)
    │  ├── IK Left Hand Loss × left_mask
    │  └── IK Right Hand Loss × right_mask
    │
    ▼
Final Losses
```

---

## 🔧 使用方法

```bash
# 训练
python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py

# 测试
python tools/test.py configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py <checkpoint>
```

---

## ⚠️ 注意事项

1. **PKL 文件要求**: 确保使用 `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 生成的 PKL 文件，包含所有必要字段

2. **图像路径**: Config 中的路径需要根据实际数据位置修改:
   - `pov_img_prefix`: Ego 视角 Equidistant 图像目录
   - `third_img_prefix`: 3rd 视角裁剪后图像目录

3. **预训练权重**: 确保以下权重文件存在:
   - `pretrained_models/vitpose_base_wholebody_converted_standard.pth`
   - `pretrained_models/vitformer_base_joint_converted_v2.pth`
   - `scripts/checkpoints/iknet_pretrain/iknet_final.pth`

4. **Visibility Threshold**: 默认 0.25，可在 config 中调整

---

## 📁 修改文件列表

| 文件 | 状态 | 描述 |
|------|------|------|
| `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py` | 新建 | 新 config 文件 |
| `mmpose/datasets/datasets/egocentric/bedlam_dual_view_hand_equidistant_dataset.py` | 新建 | 新 Dataset 类 |
| `mmpose/datasets/datasets/egocentric/__init__.py` | 修改 | 注册新 Dataset |
| `mmpose/datasets/pipelines/hand_transforms.py` | 修改 | 添加 Equidistant 相关 Pipeline |
| `mmpose/models/detectors/dual_view_joint_pose_with_hand_equidistant.py` | 新建 | 新 Detector 类 |
| `mmpose/models/detectors/__init__.py` | 修改 | 注册新 Detector |
| `mmpose/models/heads/body_joint_net_with_IKNet_gender.py` | 新建 | 新 Head 类 |
| `mmpose/models/heads/__init__.py` | 修改 | 注册新 Head |
