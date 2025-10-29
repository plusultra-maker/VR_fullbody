# BEDLAM自定义数据集训练指南

## 📋 概述

本指南说明如何使用你自己的BEDLAM数据（image folder + SMPLX npz文件）来训练EgoWholeBody模型。

## 🗂️ 数据准备流程

### 步骤1: 准备原始数据

你的原始数据应该组织成以下结构：

```
raw_data/
├── images/                    # 图片文件夹
│   ├── seq_001/
│   │   ├── frame_0000.jpg
│   │   ├── frame_0001.jpg
│   │   └── ...
│   ├── seq_002/
│   │   └── ...
│   └── ...
│
└── smplx_gt/                  # SMPLX标注文件夹
    ├── seq_001/
    │   ├── frame_0000.npz     # 包含: body_pose, betas, global_orient, transl等
    │   ├── frame_0001.npz
    │   └── ...
    ├── seq_002/
    │   └── ...
    └── ...
```

**NPZ文件必须包含的字段：**
- `body_pose`: (21, 3) 或 (63,) - 身体姿态参数
- `betas`: (10,) - 身体形状参数
- `global_orient`: (3,) - 全局旋转
- `transl`: (3,) - 全局平移
- `left_hand_pose`: (12,) 或 (15, 3) - 左手姿态（可选）
- `right_hand_pose`: (12,) 或 (15, 3) - 右手姿态（可选）

### 步骤2: 准备SMPLX模型文件

下载SMPLX模型（需要注册）：
```bash
# 从 https://smpl-x.is.tue.mpg.de/ 下载
# 解压到项目目录
mkdir -p human_models/smplx
# 将下载的 SMPLX_NEUTRAL.npz 等文件放入这个目录
```

### 步骤3: 运行预处理脚本

```bash
# 安装依赖
pip install smplx

# 运行预处理（转换为PKL格式）
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir raw_data/images \
    --smplx_dir raw_data/smplx_gt \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/train.pkl
```

**参数说明：**
- `--img_dir`: 图片根目录
- `--smplx_dir`: SMPLX npz文件根目录
- `--smplx_model_dir`: SMPLX模型文件夹
- `--output_pkl`: 输出的PKL文件路径
- `--cpu`: 如果没有GPU，添加此标志使用CPU
- `--debug`: 调试模式，遇到错误会抛出异常

**对于训练集、验证集、测试集分别运行：**
```bash
# 训练集
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir raw_data/train/images \
    --smplx_dir raw_data/train/smplx_gt \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/train.pkl

# 验证集
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir raw_data/val/images \
    --smplx_dir raw_data/val/smplx_gt \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/val.pkl

# 测试集
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir raw_data/test/images \
    --smplx_dir raw_data/test/smplx_gt \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/test.pkl
```

### 步骤4: 准备鱼眼相机参数

如果你使用鱼眼相机，需要准备相机标定文件：

**示例 `data/fisheye_camera_params.json`：**
```json
{
    "camera_model": "scaramuzza",
    "width": 1280,
    "height": 1024,
    "center": [640, 512],
    "polynomial": [0.0, 1.0, 0.0, 0.0, 0.0]
}
```

如果没有鱼眼相机，可以使用针孔相机模型（需要修改config中的pipeline）。

### 步骤5: 最终数据结构

预处理完成后，你的数据目录应该是：

```
data/my_bedlam_ego/
├── images/                        # 原始图片（软链接或复制）
│   ├── seq_001/
│   │   └── frame_0000.jpg
│   └── ...
│
├── annotations/                   # 预处理后的PKL文件
│   ├── train.pkl                  # 训练集标注
│   ├── val.pkl                    # 验证集标注
│   └── test.pkl                   # 测试集标注
│
└── fisheye_camera_params.json     # 相机参数
```

## 🚀 训练模型

### 注册数据集

确保数据集已注册到MMPose：

编辑 `mmpose/datasets/datasets/egocentric/__init__.py`：
```python
from .my_bedlam_ego_dataset import MyBedlamEgoDataset

__all__ = [
    'MyBedlamEgoDataset',
    # ... 其他数据集
]
```

### 单GPU训练

```bash
python tools/train.py \
    configs/egofullbody/my_bedlam_ego_train.py \
    --work-dir work_dirs/my_bedlam_ego_fisheye_vit
```

### 多GPU训练（推荐）

```bash
# 使用8个GPU
bash tools/dist_train.sh \
    configs/egofullbody/my_bedlam_ego_train.py \
    8 \
    --work-dir work_dirs/my_bedlam_ego_fisheye_vit
```

### 从checkpoint恢复训练

```bash
python tools/train.py \
    configs/egofullbody/my_bedlam_ego_train.py \
    --resume-from work_dirs/my_bedlam_ego_fisheye_vit/latest.pth
```

### 使用预训练模型

如果有在其他数据集上预训练的模型：

```bash
python tools/train.py \
    configs/egofullbody/my_bedlam_ego_train.py \
    --load-from pretrained_models/fisheye_vit_pretrained.pth
```

## 🧪 测试和评估

### 在测试集上评估

```bash
python tools/test.py \
    configs/egofullbody/my_bedlam_ego_train.py \
    work_dirs/my_bedlam_ego_fisheye_vit/best_mpjpe.pth \
    --eval mpjpe pa-mpjpe \
    --out work_dirs/my_bedlam_ego_fisheye_vit/test_results.pkl
```

### 可视化结果

```bash
python tools/test.py \
    configs/egofullbody/my_bedlam_ego_train.py \
    work_dirs/my_bedlam_ego_fisheye_vit/best_mpjpe.pth \
    --show-dir work_dirs/my_bedlam_ego_fisheye_vit/vis_results
```

## ⚙️ 配置调整

### 修改关节类型

在 `configs/egofullbody/my_bedlam_ego_train.py` 中：

```python
data_cfg = dict(
    joint_type='mo2cap2',  # 选项: 'mo2cap2' (15个关节), 'renderpeople' (55个), 'smplx' (127个)
    # ...
)
```

### 修改模型架构

```python
model = dict(
    backbone=dict(
        type='UndistortViT',
        embed_dim=768,  # 改为512可以减少模型大小
        depth=12,       # 改为6可以加快训练
        # ...
    ),
    keypoint_head=dict(
        joint_num=15,   # 根据joint_type调整
        # ...
    )
)
```

### 修改训练超参数

```python
optimizer = dict(
    type='Adam',
    lr=1e-4,  # 学习率
)

data = dict(
    samples_per_gpu=32,  # batch size
    # ...
)

total_epochs = 10  # 训练epoch数
```

## 📊 监控训练

### TensorBoard（可选）

在config中启用TensorBoard：

```python
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),  # 启用这一行
    ]
)
```

启动TensorBoard：
```bash
tensorboard --logdir work_dirs/my_bedlam_ego_fisheye_vit
```

## 🐛 常见问题

### 问题1: SMPLX模型加载失败

**错误:** `FileNotFoundError: SMPLX model not found`

**解决:** 确保SMPLX模型文件在正确位置：
```bash
ls human_models/smplx/
# 应该看到: SMPLX_NEUTRAL.npz, SMPLX_MALE.npz, SMPLX_FEMALE.npz
```

### 问题2: 关节映射错误

**错误:** `IndexError: index out of bounds`

**解决:** 检查预处理脚本中的关节映射函数 `extract_mo2cap2_joints` 和 `extract_renderpeople_joints`，确保索引正确。

### 问题3: 图片找不到

**错误:** `FileNotFoundError: Image not found`

**解决:** 
1. 检查 `img_prefix` 路径是否正确
2. 确保PKL中的相对路径正确
3. 可以用软链接： `ln -s /path/to/raw_data/images data/my_bedlam_ego/images`

### 问题4: CUDA内存不足

**错误:** `CUDA out of memory`

**解决:** 
- 减小batch size: `samples_per_gpu=16`
- 减少模型大小: `embed_dim=512, depth=6`
- 使用梯度累积（修改config）

### 问题5: Pipeline错误

**错误:** `KeyError: 'keypoints_2d'`

**解决:** 检查pipeline配置，确保 `Generate2DPose` 在需要2D关节的步骤之前。

## 📈 性能优化建议

1. **数据加载优化:**
   - 增加 `workers_per_gpu=8`
   - 使用SSD存储数据
   - 预先resize图片到256x256

2. **训练优化:**
   - 使用混合精度训练（需要修改config）
   - 使用更大的batch size（多GPU）
   - 使用预训练模型

3. **评估指标:**
   - 关注 PA-MPJPE（Procrustes对齐）- 更稳定
   - MPJPE 通常更严格

## 📚 相关文档

- [原始训练指南](TRAINING_GUIDE.md)
- [代码映射文档](PAPER_TO_CODE_MAPPING.md)
- [Pipeline说明](brief_egowholemocap_ppl.md)

## 💡 下一步

完成单帧训练后，可以：
1. 添加扩散模型进行时序精炼（参考 `configs/diffusion/`）
2. 添加手部模块（参考 `configs/egofullbody/egohand/`）
3. 在真实数据上fine-tune
