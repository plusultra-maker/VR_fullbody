# BEDLAM Dual-View 快速开始指南

本指南介绍如何使用双视角BEDLAM数据集进行训练。

---

## 📋 概述

**BEDLAM Dual-View**: 包含31,291对同步的POV和3rd-person鱼眼视角图像，用于训练端到端SMPLX参数预测模型。

**关键特性**:
- ✅ 双视角同步捕捉
- ✅ 完整的SMPLX参数标注
- ✅ 鱼眼相机畸变处理
- ✅ Task Token融合架构

---

## 🚀 快速开始

### 步骤1: 数据准备 (已完成)

```bash
# 1.1 检查原始数据
ls ~/images/gendered_0_499/image_part1_0_499_pov/        # 31,291张POV图
ls ~/images/gendered_0_499/image_part1_0_499_3rd_flat/   # 31,291张3rd图
ls ~/images/gendered_0_499/image_part1_0_499_gt_npz/     # 500个序列NPZ

# 1.2 运行预处理 (正在进行中...)
conda activate VR_egowholemocap
python scripts/dataset_preprocess/preprocess_bedlam_dual_data.py \
    --pov_img_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --third_img_dir ~/images/gendered_0_499/image_part1_0_499_3rd_flat \
    --smplx_dir ~/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/bedlam_dual/annotations/all_data.pkl

# 预期输出: data/bedlam_dual/annotations/all_data.pkl (~450-500 MB)
```

### 步骤2: 数据分割 (待预处理完成后)

```bash
# 2.1 分割为train/val/test (80%/10%/10%)
python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
    --input_pkl data/bedlam_dual/annotations/all_data.pkl \
    --output_dir data/bedlam_dual/annotations \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1

# 输出:
# - data/bedlam_dual/annotations/train.pkl (25,032对)
# - data/bedlam_dual/annotations/val.pkl (3,129对)
# - data/bedlam_dual/annotations/test.pkl (3,130对)

# 2.2 验证PKL文件
python scripts/dataset_preprocess/verify_bedlam_dual_pkl.py \
    --pkl_file data/bedlam_dual/annotations/train.pkl \
    --img_pov_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --img_3rd_dir ~/images/gendered_0_499/image_part1_0_499_3rd_flat

# 2.3 创建软链接
cd data/bedlam_dual
ln -s ~/images/gendered_0_499/image_part1_0_499_pov images_pov
ln -s ~/images/gendered_0_499/image_part1_0_499_3rd_flat images_3rd
cd ../..
```

### 步骤3: Dataset类实现 (下一步)

**文件**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`

关键功能:
- 加载双视角PKL
- 返回POV和3rd图片路径
- 返回SMPLX参数作为GT

### 步骤4: Pipeline扩展 (下一步)

**文件**: `mmpose/datasets/pipelines/egocentric_transform.py`

需要添加:
- `LoadDualImageFromFile`: 加载两张图片
- `Generate2DPoseDual`: 为两张图生成2D投影
- 修改现有transforms支持双图

### 步骤5: 训练配置 (下一步)

**文件**: `configs/egofullbody/bedlam_dual_view_train.py`

```python
model = dict(
    type='DualViewEgocentric3DPoseEstimator',
    ego_backbone=dict(type='UndistortViT', ...),
    third_backbone=dict(type='UndistortViT', ...),
    fusion_module=dict(type='CrossViewFusion', ...),
    regression_head=dict(type='SMPLXRegressionHead', ...),
)

data = dict(
    train=dict(
        type='BedlamDualViewDataset',
        ann_file='data/bedlam_dual/annotations/train.pkl',
        pov_img_prefix='data/bedlam_dual/images_pov',
        third_img_prefix='data/bedlam_dual/images_3rd',
        ...
    ),
)
```

---

## 📊 数据格式说明

### PKL文件结构

```python
{
    'data_list': [
        {
            # 双视角图片路径
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            
            # SMPLX参数 (训练目标)
            'smplx_params': {
                'body_pose': (63,),       # 身体姿态
                'betas': (10,),           # 身体形状
                'global_orient': (3,),    # 全局旋转
                'transl': (3,),           # 全局平移
                'left_hand_pose': (45,),  # 左手姿态
                'right_hand_pose': (45,), # 右手姿态
            },
            
            # 3D关节 (评估用)
            'mo2cap2_local_joints': (15, 3),
            'renderpeople_local_joints': (55, 3),
        },
        # ... 31,291个样本
    ]
}
```

### 图片命名规则

```
POV:  seq_XXXXXX_frame_YYYY_ego.png
3rd:  seq_XXXXXX_frame_YYYY_3rd.png

示例:
seq_000000_frame_0002_ego.png  <-->  seq_000000_frame_0002_3rd.png
```

---

## 🏗️ 模型架构

```
Input: POV Image (1024×1024) + 3rd Image (1024×1024)

┌─────────────────────┐      ┌─────────────────────┐
│ Egocentric Stream   │      │ Third-Person Stream │
├─────────────────────┤      ├─────────────────────┤
│ Fisheye Undistort   │      │ Fisheye Undistort   │
│         ↓           │      │         ↓           │
│ UndistortViT        │      │ UndistortViT        │
│         ↓           │      │         ↓           │
│ T'_ego [B,256,768]  │      │ T'_3rd + T'_task    │
└─────────────────────┘      └─────────────────────┘
            ↓                            ↓
            └────────────┬───────────────┘
                         ↓
            ┌────────────────────────┐
            │ Cross-View Fusion      │
            │ (3-layer Transformer)  │
            │                        │
            │ Input: [T'_ego,        │
            │        T'_3rd,         │
            │        T'_task]        │
            │         ↓              │
            │ Output: T''_task       │
            └────────────────────────┘
                         ↓
            ┌────────────────────────┐
            │ SMPLX Regression Head  │
            │ (MLP)                  │
            │         ↓              │
            │ SMPLX Parameters       │
            │ (229维)                │
            └────────────────────────┘
```

---

## 🎯 训练目标

**直接预测SMPLX参数 (端到端)**

不进行3D关节位置转换，直接回归:
- body_pose (63维)
- betas (10维)
- global_orient (3维)
- transl (3维)
- left_hand_pose (45维)
- right_hand_pose (45维)
- 其他参数 (60维)

**总计**: 229维

---

## 📈 评估指标

虽然训练目标是SMPLX参数，但可以使用3D关节进行评估:

1. **MPJPE**: Mean Per Joint Position Error
2. **PA-MPJPE**: Procrustes Aligned MPJPE
3. **SMPLX Param Error**: 直接比较SMPLX参数

---

## 📝 文件清单

### 已完成
- ✅ `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md` - 实施计划
- ✅ `docs/BEDLAM_DUAL_PREPROCESSING_PROGRESS.md` - 预处理进度
- ✅ `scripts/dataset_preprocess/preprocess_bedlam_dual_data.py` - 预处理脚本
- ✅ `scripts/dataset_preprocess/split_bedlam_dual_dataset.py` - 数据分割
- ✅ `scripts/dataset_preprocess/verify_bedlam_dual_pkl.py` - 验证脚本

### 待创建
- ⏳ `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`
- ⏳ `mmpose/datasets/pipelines/egocentric_transform.py` (修改)
- ⏳ `configs/egofullbody/bedlam_dual_view_train.py`
- ⏳ `mmpose/models/egocentric/dual_view_egocentric_3d_pose.py`
- ⏳ `mmpose/models/egocentric/cross_view_fusion.py`
- ⏳ `mmpose/models/egocentric/smplx_regression_head.py`

---

## 🔧 常见问题

### Q1: 预处理速度慢?
**A**: 使用GPU加速 (默认)，速度约57帧/秒。如果没有GPU，添加`--cpu`参数。

### Q2: 内存不足?
**A**: 预处理脚本逐帧处理，内存占用约2-3GB。如果不够，可以分批处理。

### Q3: SMPLX模型找不到?
**A**: 确保`human_models/smplx/`下有`SMPLX_MALE.npz`和`SMPLX_FEMALE.npz`。

### Q4: 图片配对不匹配?
**A**: 运行验证脚本检查，确保POV和3rd图片命名一致。

---

## 📚 参考文档

- `BEDLAM_EGO_DATASET_ADDED_AND_TRAINED_RECORD.md` - 单视角实现经验
- `BEDLAM_3RD_PERSON_REORGANIZATION.md` - 3rd图片重组
- `README.md` - 项目总体说明

---

**最后更新**: 2025-10-18  
**状态**: 数据预处理进行中
