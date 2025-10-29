# BEDLAM数据集配置文件分析与调整

## 📁 相关配置文件清单

### 1. 主训练配置文件
**路径**: `configs/egofullbody/my_bedlam_ego_train.py`
- 模型架构定义
- 数据pipeline
- 训练超参数
- **需要调整**: ✅ 是

### 2. Dataset类实现
**路径**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`
- 数据加载逻辑
- PKL文件解析
- **需要调整**: ⚠️ 有bug需要修复

### 3. Base配置文件
**路径**: `configs/_base_/default_runtime.py`
- 通用运行时配置
- **需要调整**: ❌ 不需要

### 4. 相机参数文件
**路径**: `mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json`
- 鱼眼相机标定参数
- **需要调整**: ⚠️ 可能需要（取决于BEDLAM相机）

---

## 🔍 图片分辨率对比

### 原始Mo2Cap2/EgoWholeMocap数据集
- **分辨率**: 1280 x 1024 (宽 x 高)
- **相机**: 鱼眼相机
- **Pipeline**: CropCircle(1024, 1280) → CropImage → Resize(256, 256)

### BEDLAM数据集
- **分辨率**: 1024 x 1024 (宽 x 高) ✅ **已确认**
- **相机**: 虚拟鱼眼相机（渲染数据）
- **Pipeline**: 需要调整 ⚠️

### 关键差异
1. **BEDLAM是正方形图片** (1024x1024)，原数据集是矩形 (1280x1024)
2. **BEDLAM是合成数据**，可能不需要CropCircle（没有真实鱼眼的黑边）
3. **相机参数可能不同**（需要确认BEDLAM是否有相机标定文件）

---

## 🔧 需要调整的配置项

### ⚠️ 紧急修复：Dataset类Bug

**文件**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`

**问题**: 文件末尾有重复的方法定义（第245-250行左右）

**需要删除**:
```python
# 删除这些重复的代码（在文件最后）
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        results = self.prepare_data(idx)
        return self.pipeline(results)
```

---

### ✅ 调整1: Pipeline - 图片尺寸

**文件**: `configs/egofullbody/my_bedlam_ego_train.py`

**原配置** (适用于1280x1024):
```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=data_cfg['camera_param_path']),
    dict(type='CropCircle', img_h=1024, img_w=1280, center=None, radius=None),  # ⚠️ 需要改
    dict(type='ResizeImage', img_h=256, img_w=256),
    # ...
]
```

**调整后** (适用于1024x1024):
```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=data_cfg['camera_param_path']),
    dict(type='CropCircle', img_h=1024, img_w=1024, center=None, radius=None),  # ✅ 改为1024x1024
    dict(type='ResizeImage', img_h=256, img_w=256),
    # ...
]
```

**或者简化**（如果BEDLAM没有鱼眼畸变黑边）:
```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=data_cfg['camera_param_path']),
    # 可以考虑移除CropCircle，直接resize
    dict(type='ResizeImage', img_h=256, img_w=256),
    # ...
]
```

---

### ✅ 调整2: 相机参数路径

**文件**: `configs/egofullbody/my_bedlam_ego_train.py`

**当前配置**:
```python
camera_param_path='data/fisheye_camera_params.json'  # ❌ 文件不存在
```

**修改为**:
```python
camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'  # ✅ 使用现有文件
```

**注意**: 
- BEDLAM使用的是虚拟相机，可能与Mo2Cap2的真实鱼眼相机参数不同
- 如果训练效果不好，可能需要为BEDLAM创建专用的相机参数文件
- 或者考虑不使用鱼眼投影，直接使用透视投影

---

### ✅ 调整3: 数据集路径

**文件**: `configs/egofullbody/my_bedlam_ego_train.py`

**当前配置**: 已正确 ✅
```python
data = dict(
    train=dict(
        type='MyBedlamEgoDataset',
        ann_file='data/my_bedlam_ego/annotations/train_split.pkl',  # ⚠️ 需要改
        img_prefix='data/my_bedlam_ego/images',
        # ...
    ),
    val=dict(
        ann_file='data/my_bedlam_ego/annotations/val.pkl',  # ✅ 已存在
        # ...
    ),
)
```

**建议修改**: 使用分割后的训练集
```python
ann_file='data/my_bedlam_ego/annotations/train_split.pkl',  # 使用80%的数据
```

---

### ✅ 调整4: Batch Size和Workers（如果显存不足）

**文件**: `configs/egofullbody/my_bedlam_ego_train.py`

**原配置**:
```python
data = dict(
    samples_per_gpu=32,  # 每个GPU的batch size
    workers_per_gpu=4,   # 每个GPU的dataloader workers
)
```

**如果显存不足，调整为**:
```python
data = dict(
    samples_per_gpu=16,  # 减半，从32降到16
    workers_per_gpu=2,   # 减少workers
)
```

**或更保守**:
```python
data = dict(
    samples_per_gpu=8,   # 进一步减少
    workers_per_gpu=2,
)
```

---

### ✅ 调整5: 训练Epochs（快速验证）

**文件**: `configs/egofullbody/my_bedlam_ego_train.py`

**原配置**:
```python
total_epochs = 10
```

**建议初次训练**:
```python
total_epochs = 3  # 先训练3个epoch验证流程
```

---

## 📝 完整修改后的配置文件

### 修改版本1: 保守配置（推荐先用这个）

```python
"""
BEDLAM Egocentric Dataset Training Config
适配 1024x1024 图片分辨率
"""

_base_ = ['../../_base_/default_runtime.py']

# 相机参数文件路径
fisheye_camera_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'

# ============ 模型配置 ============
model = dict(
    type='Egocentric3DPose',
    pretrained=None,
    backbone=dict(
        type='UndistortViT',
        img_size=(256, 256),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        fisheye2sphere_configs=dict(
            type='UndistortPatch',
            patch_num_horizontal=16,
            patch_num_vertical=16,
            camera_param_path=fisheye_camera_path
        )
    ),
    keypoint_head=dict(
        type='Heatmap3DNet',
        in_channels=768,
        num_deconv_layers=2,
        num_deconv_filters=(1024, 15 * 64),
        num_deconv_kernels=(4, 4),
        heatmap_shape=(64, 64, 64),
        joint_num=15,
        loss_keypoint=dict(type='MPJPELoss', use_target_weight=True),
    ),
    train_cfg=dict(),
    test_cfg=dict(flip_test=False)
)

# ============ 数据配置 ============
data_cfg = dict(
    image_size=[256, 256],
    heatmap_size=[64, 64],
    num_output_channels=15,
    num_joints=15,
    dataset_channel=[list(range(15))],
    inference_channel=list(range(15)),
    joint_type='mo2cap2',
    camera_param_path=fisheye_camera_path,  # ✅ 修改
)

# ============ Data Pipeline ============
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),  # ✅ 修改
    dict(type='CropCircle', img_h=1024, img_w=1024),  # ✅ 修改为1024x1024
    dict(type='ResizeImage', img_h=256, img_w=256),
    dict(type='ToTensorWithName', device='cpu', img_name='img'),
    dict(type='NormalizeTensorWithName', 
         mean=[0.485, 0.456, 0.406], 
         std=[0.229, 0.224, 0.225],
         img_name='img'),
    dict(type='Generate2DPoseConfidence'),
    dict(
        type='Collect',
        keys=['img', 'keypoints_3d', 'keypoints_3d_visible', 
              'keypoints_2d', 'keypoints_2d_visible'],
        meta_keys=['image_file']
    ),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),  # ✅ 修改
    dict(type='CropCircle', img_h=1024, img_w=1024),  # ✅ 修改
    dict(type='ResizeImage', img_h=256, img_w=256),
    dict(type='ToTensorWithName', device='cpu', img_name='img'),
    dict(type='NormalizeTensorWithName', 
         mean=[0.485, 0.456, 0.406], 
         std=[0.229, 0.224, 0.225],
         img_name='img'),
    dict(type='Generate2DPoseConfidence'),
    dict(
        type='Collect',
        keys=['img', 'keypoints_3d', 'keypoints_3d_visible'],
        meta_keys=['image_file']
    ),
]

test_pipeline = val_pipeline

# ============ 数据集配置 ============
data_root = 'data/my_bedlam_ego'

data = dict(
    samples_per_gpu=16,  # ✅ 降低到16（如果还不够改成8）
    workers_per_gpu=2,   # ✅ 降低到2
    
    train=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/train_split.pkl',  # ✅ 使用分割后的训练集
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        dset='bedlam_ego',
        test_mode=False,
    ),
    
    val=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/val.pkl',
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        dset='bedlam_ego',
        test_mode=True,
    ),
    
    test=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/test.pkl',
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        dset='bedlam_ego',
        test_mode=True,
    ),
)

# ============ 优化器配置 ============
optimizer = dict(
    type='Adam',
    lr=1e-4,
)

optimizer_config = dict(grad_clip=None)

# ============ 学习率调度 ============
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 9]
)

# ============ 训练配置 ============
total_epochs = 3  # ✅ 先训练3个epoch测试

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
    ]
)

checkpoint_config = dict(interval=1)

evaluation = dict(
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    save_best='mpjpe',
)

# ============ 运行时配置 ============
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]

# ============ 工作目录 ============
work_dir = './work_dirs/my_bedlam_ego_train_v1'

# ============ GPU配置 ============
gpu_ids = range(1)  # 使用1个GPU
```

---

## 🚀 修改步骤

### Step 1: 修复Dataset类Bug

```bash
cd /home/boyang_intern/VR_fullbody
# 打开文件删除末尾重复的 __len__ 和 __getitem__ 方法
```

### Step 2: 更新训练配置文件

```bash
# 备份原文件
cp configs/egofullbody/my_bedlam_ego_train.py configs/egofullbody/my_bedlam_ego_train.py.backup

# 使用上面的"修改版本1"替换内容
```

### Step 3: 注册Dataset

确保 `mmpose/datasets/datasets/egocentric/__init__.py` 包含:
```python
from .my_bedlam_ego_dataset import MyBedlamEgoDataset
__all__ = [..., 'MyBedlamEgoDataset']
```

### Step 4: 测试数据加载

```bash
cd /home/boyang_intern/VR_fullbody
python -c "
from mmpose.datasets import build_dataset
from mmcv import Config

cfg = Config.fromfile('configs/egofullbody/my_bedlam_ego_train.py')
dataset = build_dataset(cfg.data.train)
print(f'✅ Dataset size: {len(dataset)}')

# 测试加载一个样本
sample = dataset[0]
print(f'✅ Sample loaded successfully')
print(f'   Keys: {list(sample.keys())}')
print(f'   Image shape: {sample[\"img\"].shape}')
"
```

---

## 📊 预期结果

### 数据集统计
- **训练集**: 25,032 frames (80%)
- **验证集**: 3,129 frames (10%)
- **测试集**: 3,130 frames (10%)

### 训练配置
- **Batch size**: 16 per GPU
- **Learning rate**: 1e-4
- **Optimizer**: Adam
- **Epochs**: 3 (测试) → 10 (完整训练)

### 预计训练时间（单GPU RTX 3090）
- **每个epoch**: ~45-60分钟
- **3个epoch**: ~2-3小时
- **10个epoch**: ~7-10小时

---

## ⚠️ 可能遇到的问题

### 问题1: 相机投影错误
**现象**: `Generate2DPose` 报错
**原因**: BEDLAM虚拟相机与真实鱼眼相机参数不匹配
**解决**: 考虑跳过鱼眼投影，或为BEDLAM创建专用相机参数

### 问题2: CropCircle裁剪黑边
**现象**: 图片被错误裁剪
**原因**: BEDLAM渲染图没有鱼眼黑边
**解决**: 移除CropCircle步骤，直接resize

### 问题3: 显存不足
**现象**: CUDA out of memory
**解决**: 
- 降低 `samples_per_gpu` 到 8 或 4
- 降低 `image_size` 到 [128, 128]

### 问题4: 训练不收敛
**现象**: Loss不下降
**原因**: 
1. 相机参数不匹配
2. 数据增强过度
3. 学习率太大/太小
**解决**: 检查数据可视化，调整超参数

---

## 📝 下一步

完成配置修改后：
1. 运行数据加载测试
2. 启动训练
3. 监控训练日志
4. 保存训练记录到 `BEDLAM_TRAINING_LOG.md`
