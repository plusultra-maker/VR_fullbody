# BEDLAM Baseline配置修改说明

**日期**: 2025-10-20  
**目的**: 根据TODO_list.md中的baseline要求，修改配置文件

---

## 📋 TODO要求总结

### Baseline要求：
1. ❌ **不crop circle** - BEDLAM图像已经是1024×1024正方形
2. ❌ **不使用任何2D loss** - 鱼眼数学模型不确定，2D投影可能不准确
3. ✅ **加载ViT预训练权重** - `pretrained_models/vitpose_base_coco_aic_mpii.pth`
4. ✅ **UndistortPatch保持与原代码一致** - 但适配正方形图像
5. ✅ **只使用3D joint loss** - Heatmap3DNet输出3D关节位置

---

## 🔧 具体修改内容

### 新配置文件
创建: `configs/egofullbody/my_bedlam_ego_baseline.py`

### 修改对比表

| 项目 | 原始配置 (undistort_vit_heatmap_3d.py) | Baseline配置 (my_bedlam_ego_baseline.py) | 原因 |
|-----|---------------------------------------|------------------------------------------|------|
| **预训练权重** | `load_from='/path.../best_mpjpe_epoch_7.pth'` | `pretrained='pretrained_models/vitpose_base_coco_aic_mpii.pth'` | 使用ViT预训练权重初始化 |
| **图像尺寸** | `image_w=1280` | `image_w=1024` | BEDLAM是1024×1024正方形 |
| **裁剪为正方形** | `crop_to_square=True` | `crop_to_square=False` | 已经是正方形，无需裁剪 |
| **Pipeline: CropCircle** | ✅ 保留 | ❌ 移除 | BEDLAM无黑色圆形边界 |
| **Pipeline: CropImage** | ✅ 保留 (裁剪左右128像素) | ❌ 移除 | 无需裁剪黑边 |
| **Pipeline: Generate2DPose** | ✅ 使用 | ✅ 保留（仅用于可视化） | 不用于loss计算 |
| **Loss配置** | `MPJPELoss` | `MPJPELoss` | ✅ 只使用3D loss |
| **数据集类** | `RenderpeopleMixamoDataset` | `MyBedlamEgoDataset` | 自定义BEDLAM数据集 |
| **Batch size** | 64 | 32 | 根据GPU内存调整 |
| **学习率** | 1e-5 | 1e-4 | 使用标准学习率 |

---

## 📝 详细修改说明

### 1. 模型配置修改

#### 1.1 添加预训练权重
```python
model = dict(
    type='Egocentric3DPoseEstimator',
    # ⭐ 新增: 加载ViT预训练权重
    pretrained='pretrained_models/vitpose_base_coco_aic_mpii.pth',
    ...
)
```

**验证文件存在**:
```bash
ls -lh pretrained_models/vitpose_base_coco_aic_mpii.pth
# -rw-rw-r-- 1 boyang_intern boyang_intern 335M Oct 20 15:30 vitpose_base_coco_aic_mpii.pth
```

#### 1.2 UndistortPatch配置
```python
fisheye2sphere_configs=dict(
    type='UndistortPatch',
    input_feature_height=256,
    input_feature_width=256,
    # ⭐ 修改: BEDLAM是正方形
    image_h=1024,          # 原始: 1024
    image_w=1024,          # 原始: 1280 → 修改为1024
    patch_num_horizontal=16,
    patch_num_vertical=16,
    patch_size=(0.1, 0.1),
    patch_pixel_number=(16, 16),
    # ⭐ 修改: 不需要裁剪
    crop_to_square=False,  # 原始: True → 修改为False
    camera_param_path=fisheye_camera_path,
)
```

**为什么修改？**
- BEDLAM图像是1024×1024，不是1024×1280
- 无需裁剪左右黑边变为正方形

#### 1.3 Loss配置
```python
keypoint_head=dict(
    type='Heatmap3DNet',
    ...
    # ⭐ 确认: 只使用3D MPJPE loss
    loss_keypoint=dict(type='MPJPELoss', use_target_weight=True),
    # ❌ 没有2D loss配置
)
```

---

### 2. Pipeline修改

#### 2.1 训练Pipeline对比

**原始Pipeline**:
```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='CropCircle', img_h=1024, img_w=1280),              # ❌ 删除
    dict(type='Generate2DPose', fisheye_model_path=...),
    dict(type='CropImage', crop_left=128, crop_right=128, ...),   # ❌ 删除
    dict(type='ResizeImage', img_h=256, img_w=256),
    ...
]
```

**Baseline Pipeline**:
```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    # ⭐ 移除CropCircle - BEDLAM无圆形边界
    dict(type='Generate2DPose', fisheye_model_path=...),  # 保留用于可视化
    # ⭐ 移除CropImage - 无需裁剪黑边
    dict(type='ResizeImage', img_h=256, img_w=256),
    ...
]
```

#### 2.2 为什么保留Generate2DPose？

虽然不使用2D loss，但保留Generate2DPose有以下用途：
1. **可视化**: 在验证时可以可视化2D投影结果
2. **元信息**: `joints_2d`字段可能在代码其他地方使用
3. **调试**: 可以检查鱼眼投影是否合理

**注意**: Generate2DPose的输出**不参与loss计算**！

---

## 🔍 需要注意的代码依赖

### 检查UndistortPatch实现

**文件**: `mmpose/models/egocentric/undistort_transformer/undistort_patch.py`

关键代码片段：
```python
class UndistortPatch(nn.Module):
    def _project_patches_to_original_image(self, patch_coordinate_list):
        ...
        if self.crop_to_square:  # ⭐ 我们设置为False
            crop_left = (self.image_w - self.image_h) // 2
            pos_2d_np[:, :, 0] = pos_2d_np[:, :, 0] - crop_left
        ...
```

**验证逻辑**:
- `crop_to_square=False` → 不执行裁剪逻辑 ✅
- `image_w=1024, image_h=1024` → 正方形图像 ✅

---

## 📊 数据流对比

### 原始工作 (RenderPeople + Mixamo)
```
原始图像: 1024×1280 (带黑边)
    ↓ CropCircle (裁剪圆形外的黑色区域)
圆形图像: 1024×1280
    ↓ CropImage (裁剪左右各128像素)
正方形图像: 1024×1024
    ↓ ResizeImage
模型输入: 256×256
```

### BEDLAM Baseline
```
原始图像: 1024×1024 (正方形，无黑边)
    ↓ (无需CropCircle)
    ↓ (无需CropImage)
    ↓ ResizeImage
模型输入: 256×256
```

**优势**: 
- ✅ 减少预处理步骤
- ✅ 避免信息损失
- ✅ 更简洁的pipeline

---

## 🚀 训练命令

### 快速测试 (Debug配置)
```bash
# 使用debug配置快速测试2个epoch
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_debug.py \
    --work-dir work_dirs/bedlam_baseline_debug
```

### 完整训练 (Baseline配置)
```bash
# 使用baseline配置训练10个epoch
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_baseline.py \
    --work-dir work_dirs/bedlam_baseline
```

### 后台训练 (使用tmux)
```bash
tmux new -s bedlam_baseline
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_baseline.py
# Ctrl+B, D 分离会话
```

---

## ✅ 配置验证清单

- [x] **预训练权重文件存在**: `pretrained_models/vitpose_base_coco_aic_mpii.pth` ✅
- [x] **UndistortPatch参数正确**: `image_w=1024, crop_to_square=False` ✅
- [x] **Pipeline移除CropCircle**: ✅
- [x] **Pipeline移除CropImage**: ✅
- [x] **只使用3D loss**: `MPJPELoss` ✅
- [x] **数据集路径正确**: `data/my_bedlam_ego/annotations/train_split.pkl` ✅

---

## 🔮 预期结果

### Baseline目标
1. **成功加载预训练权重** - ViT backbone初始化
2. **正确处理正方形图像** - UndistortPatch适配1024×1024
3. **训练稳定** - 只使用3D loss
4. **MPJPE指标** - 与原始工作可比较

### 后续实验
根据Baseline结果，进行：
- Dual-view fusion实验
- SMPLX参数回归
- 手部+脸部细化

---

## 📚 相关文件

| 文件 | 说明 |
|-----|------|
| `configs/egofullbody/my_bedlam_ego_baseline.py` | ⭐ 新的baseline配置 |
| `configs/egofullbody/my_bedlam_ego_train.py` | 旧的训练配置（保留） |
| `configs/egofullbody/my_bedlam_ego_debug.py` | Debug配置（快速测试） |
| `configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py` | 原始工作配置（参考） |
| `TODO_list.md` | 实验计划和要求 |

---

## 🐛 可能的问题和解决方案

### 问题1: 预训练权重加载失败
```python
# 错误示例
RuntimeError: Error(s) in loading state_dict for UndistortViT:
    size mismatch for xxx
```

**解决方案**:
- 检查预训练权重是否是ViT-Base (embed_dim=768)
- 使用`strict=False`允许部分加载
- 查看日志确认哪些层被初始化

### 问题2: UndistortPatch坐标超出范围
```python
# 如果image_w设置错误，grid_sample会报错
```

**解决方案**:
- 确认`image_w=1024`（不是1280）
- 检查`crop_to_square=False`
- 验证BEDLAM图像确实是1024×1024

### 问题3: Generate2DPose依赖
```python
# 某些代码可能假设存在joints_2d字段
KeyError: 'joints_2d'
```

**解决方案**:
- 保留Generate2DPose在pipeline中
- 在meta_keys中包含'joints_2d'
- 仅在forward_train中忽略2D数据

---

## 📖 参考资料

1. **原始工作配置**: `configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py`
2. **UndistortPatch源码**: `mmpose/models/egocentric/undistort_transformer/undistort_patch.py`
3. **BEDLAM数据集**: `data/my_bedlam_ego/`
4. **模型架构文档**: `MODEL_PIPELINE_DETAILED_EXPLANATION.md`

---

**创建日期**: 2025-10-20  
**配置文件**: `my_bedlam_ego_baseline.py`  
**状态**: ✅ 准备就绪
