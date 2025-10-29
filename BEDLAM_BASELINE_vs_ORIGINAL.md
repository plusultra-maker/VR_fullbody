# BEDLAM Baseline vs 原始配置对比

## 核心修改对照表

### 1️⃣ 模型配置 (Model Config)

```diff
model = dict(
    type='Egocentric3DPoseEstimator',
-   pretrained=None,
+   pretrained='pretrained_models/vitpose_base_coco_aic_mpii.pth',  # ⭐ 加载ViT预训练
    
    backbone=dict(
        type='UndistortViT',
        fisheye2sphere_configs=dict(
            type='UndistortPatch',
-           image_h=1024,
-           image_w=1280,              # 原始图像1024×1280
+           image_h=1024,
+           image_w=1024,              # ⭐ BEDLAM图像1024×1024
            
-           crop_to_square=True,       # 需要裁剪为正方形
+           crop_to_square=False,      # ⭐ 已经是正方形
        )
    ),
    
    keypoint_head=dict(
        type='Heatmap3DNet',
        loss_keypoint=dict(
            type='MPJPELoss',          # ✅ 只使用3D loss
            use_target_weight=True
        ),
    ),
)
```

**关键变化**:
- ✅ 添加ViT预训练权重
- ✅ 适配1024×1024正方形图像
- ✅ 无需裁剪为正方形

---

### 2️⃣ Pipeline配置 (Data Pipeline)

#### 训练Pipeline对比

```diff
train_pipeline = [
    dict(type='LoadImageFromFile'),
    
-   # 原始: 裁剪圆形区域
-   dict(type='CropCircle', img_h=1024, img_w=1280),
    
+   # ⭐ BEDLAM: 跳过CropCircle（已经是正方形，无圆形黑边）
    
    # 保留: 生成2D投影（用于可视化，不用于loss）
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),
    
-   # 原始: 裁剪左右黑边（128像素）
-   dict(type='CropImage', crop_left=128, crop_right=128, crop_top=0, crop_bottom=0),
    
+   # ⭐ BEDLAM: 跳过CropImage（无黑边）
    
    dict(type='ResizeImage', img_h=256, img_w=256),
    dict(type='Generate2DPoseConfidence'),
    dict(type='ToTensor'),
    dict(type='NormalizeTensor', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    
    dict(
        type='Collect',
        keys=[
            'img', 
            'keypoints_3d', 
            'keypoints_3d_visible',
        ],
        meta_keys=['image_file', 'joints_2d']
    ),
]
```

**Pipeline简化**:
```
原始 (5步): LoadImage → CropCircle → Generate2D → CropImage → Resize
BEDLAM (3步): LoadImage → Generate2D → Resize  ✅ 减少2步
```

---

### 3️⃣ 数据集配置 (Dataset Config)

```diff
data = dict(
-   samples_per_gpu=64,    # 原始: 大batch size
+   samples_per_gpu=32,    # ⭐ BEDLAM: 调整为32
    
    workers_per_gpu=4,
    
    train=dict(
-       type='RenderpeopleMixamoDataset',
-       ann_file='path_to_dataset/renderpeople_mixamo_labels_old.pkl',
-       img_prefix='path_to_dataset',
        
+       type='MyBedlamEgoDataset',                                    # ⭐ 自定义数据集
+       ann_file='data/my_bedlam_ego/annotations/train_split.pkl',    # ⭐ BEDLAM训练集
+       img_prefix='data/my_bedlam_ego/images',
        
        data_cfg=data_cfg,
        pipeline=train_pipeline,
-       test_mode=False,
+       dset='bedlam_ego',                                             # ⭐ 数据集标识
+       test_mode=False,
    ),
    
    val=dict(
-       type='MocapStudioDataset',
+       type='MyBedlamEgoDataset',
+       ann_file='data/my_bedlam_ego/annotations/val.pkl',
+       img_prefix='data/my_bedlam_ego/images',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
+       dset='bedlam_ego',
        test_mode=True,
    ),
)
```

---

### 4️⃣ 训练配置 (Training Config)

```diff
optimizer = dict(
    type='Adam',
-   lr=1e-5,         # 原始: 小学习率
+   lr=1e-4,         # ⭐ BEDLAM: 标准学习率
)

lr_config = dict(
    policy='step',
    warmup='linear',
-   warmup_iters=100,
+   warmup_iters=500,   # ⭐ 更长的warmup
    warmup_ratio=0.001,
    step=[8, 9]
)

total_epochs = 10    # ✅ 保持一致

evaluation = dict(
-   res_folder='/path_to_work_dirs/undistort_vit_heatmap_3d',
+   res_folder='./work_dirs/bedlam_baseline',
    
    interval=1,
-   metric='mpjpe',
+   metric=['mpjpe', 'pa-mpjpe'],  # ⭐ 两个指标
    save_best='mpjpe',
    rule='less'
)
```

---

## 📊 完整数据流对比

### 原始工作 (RenderPeople)
```
┌─────────────────────────────────────────────────────────────┐
│ 输入: 1024×1280鱼眼图像 (带圆形黑边)                        │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ CropCircle: 裁剪圆形外的黑色区域                             │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ Generate2DPose: 3D→2D投影 (用于2D loss)                     │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ CropImage: 裁剪左右各128像素 (1024×1280→1024×1024)          │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ ResizeImage: 1024×1024 → 256×256                            │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ UndistortPatch:                                              │
│   - image_w=1280 → crop_to_square=True → 去除左右128像素    │
│   - 在球面上采样256个patch                                   │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ UndistortViT: 提取特征                                       │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ Heatmap3DNet: 预测3D关节                                     │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ Loss: MPJPELoss (3D) + 2D loss                              │
└─────────────────────────────────────────────────────────────┘
```

### BEDLAM Baseline
```
┌─────────────────────────────────────────────────────────────┐
│ 输入: 1024×1024鱼眼图像 (正方形，无黑边)                     │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ ⭐ 跳过CropCircle (无圆形黑边)                               │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ Generate2DPose: 3D→2D投影 (仅用于可视化，不用于loss)        │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ ⭐ 跳过CropImage (已经是正方形)                              │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ ResizeImage: 1024×1024 → 256×256                            │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ UndistortPatch:                                              │
│   - image_w=1024 → crop_to_square=False → 不裁剪            │
│   - 在球面上采样256个patch                                   │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ UndistortViT: 提取特征 (加载ViT预训练权重)                   │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ Heatmap3DNet: 预测3D关节                                     │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ ⭐ Loss: 只使用MPJPELoss (3D)，无2D loss                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎯 关键差异总结

| 方面 | 原始工作 | BEDLAM Baseline | 原因 |
|-----|---------|----------------|------|
| **图像格式** | 1024×1280 (带黑边) | 1024×1024 (正方形) | BEDLAM数据集特性 |
| **CropCircle** | ✅ 需要 | ❌ 不需要 | 无圆形黑边 |
| **CropImage** | ✅ 需要 (裁剪128px) | ❌ 不需要 | 已经是正方形 |
| **crop_to_square** | True | False | 无需在UndistortPatch中再次裁剪 |
| **预训练权重** | 无 (或训练好的checkpoint) | ViT预训练 | 提升收敛速度 |
| **2D Loss** | 可能使用 | ❌ 不使用 | 鱼眼模型不确定 |
| **学习率** | 1e-5 | 1e-4 | 从头训练需要更大lr |
| **Pipeline步骤** | 5步 | 3步 | 更简洁 |

---

## ✅ 验证清单

### 配置文件验证
```bash
# 检查语法
python -m py_compile configs/egofullbody/my_bedlam_ego_baseline.py
# ✅ 配置文件Python语法正确

# 检查预训练权重
ls -lh pretrained_models/vitpose_base_coco_aic_mpii.pth
# ✅ -rw-rw-r-- 1 ... 335M Oct 20 15:30 vitpose_base_coco_aic_mpii.pth

# 检查数据集
ls data/my_bedlam_ego/annotations/
# ✅ train_split.pkl  val.pkl  test.pkl
```

### 训练前检查
- [ ] GPU可用性: `nvidia-smi` 确认GPU:5空闲
- [ ] 数据集完整: 31,291张图片存在
- [ ] 预训练权重: vitpose_base_coco_aic_mpii.pth存在
- [ ] 工作目录: work_dirs/bedlam_baseline创建

---

## 🚀 启动训练

### 1. Debug模式 (快速测试)
```bash
# 2个epoch，快速验证配置正确性
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_debug.py
```

### 2. Baseline完整训练
```bash
# 10个epoch，baseline实验
tmux new -s bedlam_baseline
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_baseline.py
# Ctrl+B, D 分离
```

### 3. 监控训练
```bash
# 查看日志
tail -f work_dirs/bedlam_baseline/*/log.txt

# 查看GPU占用
watch -n 1 nvidia-smi
```

---

## 📈 预期结果

### Epoch 1 (with pretrained weights)
```
预期loss: ~0.3-0.5 (因为有ViT预训练)
MPJPE: ~150-200mm
PA-MPJPE: ~100-150mm
```

### Epoch 10 (收敛)
```
预期loss: ~0.1-0.2
MPJPE: <100mm
PA-MPJPE: <80mm
```

**注意**: 如果loss一直很高，可能需要检查：
1. 鱼眼相机参数是否正确
2. 3D ground truth坐标系是否对齐
3. UndistortPatch的image_w/h设置

---

## 📝 修改记录

| 日期 | 修改内容 | 原因 |
|-----|---------|------|
| 2025-10-20 | 创建baseline配置 | 根据TODO_list.md要求 |
| 2025-10-20 | 移除CropCircle | BEDLAM是正方形 |
| 2025-10-20 | 添加ViT预训练 | 加速收敛 |
| 2025-10-20 | 移除2D loss | 鱼眼模型不确定 |

---

**配置文件**: `configs/egofullbody/my_bedlam_ego_baseline.py`  
**文档**: `BEDLAM_BASELINE_CONFIG_CHANGES.md`  
**状态**: ✅ 准备就绪
