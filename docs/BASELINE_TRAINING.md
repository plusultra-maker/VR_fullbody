# Baseline训练指南：从图片+SMPLX到全身姿态模型

## 🎯 训练目标

使用你的数据（**图片 + SMPLX npz文件**）训练：
1. ✅ **单帧全身姿态估计模型**（FisheyeViT + 3D Heatmap）
2. ✅ **手部姿态估计模型**（可选，如果需要）
3. ❌ ~~扩散模型~~（不训练，这是独立的时序精炼模块）

---

## 📦 步骤概览

```
步骤1: 理解原始数据格式 → PKL标注文件结构
步骤2: 编写数据转换脚本 → SMPLX npz → 3D关键点
步骤3: 生成PKL标注文件 → 训练集/验证集
步骤4: 创建自定义Dataset类 → 继承RenderpeopleMixamoDataset
步骤5: 修改训练配置文件 → 指向你的数据
步骤6: 开始训练 → 全身姿态模型
```

---

## 📝 步骤1: 理解原始数据格式

### 原始PKL标注文件结构

从代码中看到，原始数据集使用的PKL文件格式：

```python
{
    'data_list': [
        {
            'img_path': 'renderpeople_adanna/seq_001/frame_0001.png',  # 相对路径
            'depth_path': '...',                                        # 深度图（可选）
            'seg_path': '...',                                          # 分割图（可选）
            
            # 关键！3D关键点 (局部坐标系，即相机坐标系)
            'mo2cap2_local_joints': np.array(15, 3),  # 15个身体关节
            # 或者
            'renderpeople_local_joints': np.array(73, 3),  # 73个全身关节（含手）
        },
        ...  # 更多帧
    ]
}
```

### 你的数据格式

```
your_dataset/
├── images/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
└── smplx/
    ├── 0001.npz  ← 包含 body_pose, betas, global_orient, transl等
    ├── 0002.npz
    └── ...
```

---

## 🔧 步骤2: 编写数据转换脚本

### 核心任务：SMPLX参数 → 3D关节位置

创建文件 `scripts/prepare_baseline_data.py`：

```python
#!/usr/bin/env python3
"""
将图片+SMPLX npz转换为训练所需的PKL标注文件
"""

import os
import pickle
import numpy as np
import torch
import smplx
from tqdm import tqdm
import glob
import argparse

# ===========================
# 关键配置
# ===========================
# Mo2Cap2身体关节定义（15个关节）
MO2CAP2_JOINT_NAMES = [
    'pelvis',       # 0
    'left_hip',     # 1
    'right_hip',    # 2
    'spine1',       # 3
    'left_knee',    # 4
    'right_knee',   # 5
    'spine2',       # 6
    'left_ankle',   # 7
    'right_ankle',  # 8
    'spine3',       # 9
    'left_foot',    # 10
    'right_foot',   # 11
    'neck',         # 12
    'left_collar',  # 13
    'right_collar', # 14
]

# SMPLX关节索引到Mo2Cap2的映射（需要根据实际情况调整）
# SMPLX有127个关节，我们只取15个身体关节
SMPLX_TO_MO2CAP2 = {
    0: 0,   # pelvis
    1: 1,   # left_hip
    2: 2,   # right_hip
    3: 3,   # spine1
    4: 4,   # left_knee
    5: 5,   # right_knee
    6: 6,   # spine2 (可能需要调整)
    7: 7,   # left_ankle
    8: 8,   # right_ankle
    9: 9,   # spine3 (可能需要调整)
    10: 10, # left_foot
    11: 11, # right_foot
    12: 12, # neck
    13: 13, # left_collar (可能需要调整)
    14: 14, # right_collar (可能需要调整)
}


def load_smplx_model(model_path, gender='neutral'):
    """加载SMPLX模型"""
    model = smplx.create(
        model_path=model_path,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz'
    )
    return model


def smplx_to_joints(smplx_model, smplx_params):
    """
    将SMPLX参数转换为3D关节位置
    
    Args:
        smplx_model: SMPLX模型实例
        smplx_params: 从npz加载的参数字典
    
    Returns:
        joints_3d: (N, 3) 关节位置（局部坐标系）
    """
    # 转换为torch张量
    body_pose = torch.tensor(smplx_params['body_pose'], dtype=torch.float32).reshape(1, -1)
    betas = torch.tensor(smplx_params['betas'], dtype=torch.float32).reshape(1, -1)
    global_orient = torch.tensor(smplx_params['global_orient'], dtype=torch.float32).reshape(1, -1)
    transl = torch.tensor(smplx_params['transl'], dtype=torch.float32).reshape(1, -1)
    
    # SMPLX前向传播
    output = smplx_model(
        body_pose=body_pose,
        betas=betas,
        global_orient=global_orient,
        transl=transl,
        return_verts=True
    )
    
    # 获取关节位置 (1, 127, 3)
    joints_full = output.joints.detach().cpu().numpy()[0]  # (127, 3)
    
    # 提取Mo2Cap2的15个关节
    joints_mo2cap2 = np.zeros((15, 3), dtype=np.float32)
    for mo2cap2_idx, smplx_idx in SMPLX_TO_MO2CAP2.items():
        joints_mo2cap2[mo2cap2_idx] = joints_full[smplx_idx]
    
    return joints_mo2cap2


def create_annotation_file(
    image_dir,
    smplx_dir,
    output_pkl,
    smplx_model_path,
    img_extension='.jpg',
    relative_img_prefix='images'
):
    """
    生成PKL标注文件
    
    Args:
        image_dir: 图片目录
        smplx_dir: SMPLX npz目录
        output_pkl: 输出PKL文件路径
        smplx_model_path: SMPLX模型路径（human_models/smplx）
        img_extension: 图片扩展名
        relative_img_prefix: 图片相对路径前缀
    """
    # 加载SMPLX模型
    print("Loading SMPLX model...")
    smplx_model = load_smplx_model(smplx_model_path, gender='neutral')
    
    # 获取所有图片文件
    image_files = sorted(glob.glob(os.path.join(image_dir, f'*{img_extension}')))
    print(f"Found {len(image_files)} images")
    
    data_list = []
    
    for img_path in tqdm(image_files, desc="Processing"):
        # 获取对应的npz文件
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        npz_path = os.path.join(smplx_dir, f"{base_name}.npz")
        
        if not os.path.exists(npz_path):
            print(f"Warning: Missing npz for {base_name}, skipping...")
            continue
        
        # 加载SMPLX参数
        try:
            smplx_params = np.load(npz_path)
        except Exception as e:
            print(f"Error loading {npz_path}: {e}")
            continue
        
        # 转换为3D关节
        try:
            joints_3d = smplx_to_joints(smplx_model, smplx_params)
        except Exception as e:
            print(f"Error converting {base_name}: {e}")
            continue
        
        # 构建数据项
        data_item = {
            'img_path': os.path.join(relative_img_prefix, os.path.basename(img_path)),
            'depth_path': '',  # 如果没有深度图，留空
            'seg_path': '',    # 如果没有分割图，留空
            'mo2cap2_local_joints': joints_3d,  # (15, 3)
        }
        
        data_list.append(data_item)
    
    # 保存为PKL
    print(f"Saving {len(data_list)} samples to {output_pkl}")
    with open(output_pkl, 'wb') as f:
        pickle.dump({'data_list': data_list}, f)
    
    print("Done!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Path to image directory')
    parser.add_argument('--smplx_dir', type=str, required=True,
                        help='Path to SMPLX npz directory')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='Output PKL annotation file')
    parser.add_argument('--smplx_model_path', type=str, 
                        default='human_models/smplx',
                        help='Path to SMPLX model files')
    parser.add_argument('--img_extension', type=str, default='.jpg',
                        help='Image file extension')
    parser.add_argument('--relative_prefix', type=str, default='images',
                        help='Relative path prefix in PKL')
    
    args = parser.parse_args()
    
    create_annotation_file(
        image_dir=args.image_dir,
        smplx_dir=args.smplx_dir,
        output_pkl=args.output_pkl,
        smplx_model_path=args.smplx_model_path,
        img_extension=args.img_extension,
        relative_img_prefix=args.relative_prefix
    )


if __name__ == '__main__':
    main()
```

---

## ⚙️ 步骤3: 生成PKL标注文件

### 3.1 准备SMPLX模型文件

```bash
# 下载SMPLX模型（如果还没有）
# 从 https://smpl-x.is.tue.mpg.de/ 下载 SMPLX_NEUTRAL.npz

mkdir -p human_models/smplx
# 将下载的文件放到 human_models/smplx/ 目录
```

### 3.2 运行转换脚本

```bash
conda activate VR_egowholemocap

# 生成训练集标注
python scripts/prepare_baseline_data.py \
    --image_dir /path/to/your/images \
    --smplx_dir /path/to/your/smplx \
    --output_pkl /path/to/dataset/train_annotations.pkl \
    --smplx_model_path human_models/smplx

# 如果有验证集，同样处理
python scripts/prepare_baseline_data.py \
    --image_dir /path/to/your/val_images \
    --smplx_dir /path/to/your/val_smplx \
    --output_pkl /path/to/dataset/val_annotations.pkl \
    --smplx_model_path human_models/smplx
```

### 3.3 验证生成的PKL

```python
import pickle
import numpy as np

# 检查PKL文件
with open('train_annotations.pkl', 'rb') as f:
    data = pickle.load(f)

print(f"Total samples: {len(data['data_list'])}")
print("\nFirst sample:")
sample = data['data_list'][0]
print(f"  img_path: {sample['img_path']}")
print(f"  joints shape: {sample['mo2cap2_local_joints'].shape}")  # 应该是 (15, 3)
print(f"  joints range: [{sample['mo2cap2_local_joints'].min():.2f}, {sample['mo2cap2_local_joints'].max():.2f}]")
```

---

## 🗂️ 步骤4: 组织数据目录结构

确保你的数据目录结构如下：

```
/path/to/your/dataset/
├── images/                      # 所有图片
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
├── smplx/                       # SMPLX npz（可选保留）
│   ├── 0001.npz
│   └── ...
├── train_annotations.pkl        # ← 训练标注（步骤3生成）
├── val_annotations.pkl          # ← 验证标注（步骤3生成）
└── fisheye_camera.json          # ← 相机参数（需要准备）
```

---

## 📷 步骤5: 准备相机参数文件

创建 `fisheye_camera.json` （如果你有鱼眼相机）：

```json
{
    "model_type": "scaramuzza",
    "image_width": 1280,
    "image_height": 1024,
    "cx": 640.0,
    "cy": 512.0,
    "affine_param_1": 1.0,
    "affine_param_2": 0.0,
    "poly_coeff": [
        -1.234e+03,
        0.000e+00,
        1.234e-03,
        -5.678e-07,
        9.012e-10
    ]
}
```

**⚠️ 重要问题：**
- **你的图片是鱼眼相机拍的吗？**
- 如果不是鱼眼，需要修改配置文件，去掉鱼眼去畸变部分。

---

## 🔧 步骤6: 创建训练配置文件

复制并修改配置文件：

```bash
cd /home/boyang_intern/VR_fullbody

# 创建你的配置目录
mkdir -p configs/baseline

# 复制原始配置
cp configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py \
   configs/baseline/my_baseline_train.py
```

然后编辑 `configs/baseline/my_baseline_train.py`：

```python
# ===== 修改这些路径 =====
dataset_root = '/path/to/your/dataset'  # 你的数据集根目录
train_ann_file = 'train_annotations.pkl'  # 训练标注
val_ann_file = 'val_annotations.pkl'      # 验证标注
fisheye_camera_path = f'{dataset_root}/fisheye_camera.json'

# ===== 数据配置 =====
data = dict(
    samples_per_gpu=16,  # 根据你的GPU内存调整（4090可以用32-64）
    workers_per_gpu=4,
    train=dict(
        type='RenderpeopleMixamoDataset',  # 使用原始Dataset类
        ann_file=f'{dataset_root}/{train_ann_file}',
        img_prefix=dataset_root,
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        dset='renderpeople_old',  # 使用旧格式
    ),
    val=dict(
        type='RenderpeopleMixamoDataset',
        ann_file=f'{dataset_root}/{val_ann_file}',
        img_prefix=dataset_root,
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        dset='renderpeople_old',
        test_mode=True,
    ),
    test=dict(
        type='RenderpeopleMixamoDataset',
        ann_file=f'{dataset_root}/{val_ann_file}',
        img_prefix=dataset_root,
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        dset='renderpeople_old',
        test_mode=True,
    ),
)

# ===== 模型配置（保持不变，只训练全身姿态）=====
model = dict(
    type='Egocentric3DPoseEstimator',  # 这是全身姿态估计器
    backbone=dict(type='UndistortViT', ...),  # FisheyeViT
    keypoint_head=dict(type='Heatmap3DNet', ...),  # 3D热图head
)

# ===== 训练设置 =====
optimizer = dict(type='Adam', lr=1e-4)
total_epochs = 20  # 根据数据量调整

# ===== 输出路径 =====
work_dir = './work_dirs/baseline_fullbody'
```

---

## 🚀 步骤7: 开始训练

### 7.1 下载预训练ViT模型

```bash
# 下载原始ViT预训练权重
cd /home/boyang_intern/VR_fullbody
mkdir -p pretrained_models

# 从README提到的NextCloud下载
# 链接: https://nextcloud.mpi-klsb.mpg.de/index.php/s/qJWCRc8EApcpP4r
# 下载后放到 pretrained_models/ 目录
```

### 7.2 测试数据加载

```bash
# 先测试能否正确加载数据（不训练）
python tools/train.py configs/baseline/my_baseline_train.py \
    --validate \
    --cfg-options data.samples_per_gpu=1
```

### 7.3 正式训练

```bash
# 单GPU训练
python tools/train.py configs/baseline/my_baseline_train.py

# 或多GPU训练（推荐）
bash tools/dist_train.sh configs/baseline/my_baseline_train.py 4  # 4张GPU
```

### 7.4 监控训练

训练日志和权重会保存在 `work_dirs/baseline_fullbody/`：

```bash
# 查看训练日志
tail -f work_dirs/baseline_fullbody/log.txt

# 查看TensorBoard（如果配置了）
tensorboard --logdir work_dirs/baseline_fullbody
```

---

## ❓ 关键问题需要你回答

在运行脚本前，请回答以下问题：

### 1. 图片类型
- **你的图片是鱼眼相机拍的吗？**
- 如果不是，需要修改配置去掉 `UndistortViT` 中的 `fisheye2sphere_configs`

### 2. 相机参数
- **有相机内参和畸变系数吗？**
- 如果没有，需要用占位符或者估计值

### 3. 坐标系
- **SMPLX参数在哪个坐标系？**
  - 世界坐标系？→ 需要转换到相机坐标系
  - 相机坐标系？→ 可以直接使用

### 4. SMPLX关节映射
- **需要确认SMPLX的15个关节索引对应Mo2Cap2的哪些关节**
- 脚本中的 `SMPLX_TO_MO2CAP2` 映射可能需要调整

### 5. 数据量
- **你有多少训练样本？**
- 如果少于10k，建议降低模型复杂度或使用更多数据增强

---

## 🛠️ 如果不是鱼眼相机

如果你的图片是普通相机（非鱼眼），修改配置：

```python
# configs/baseline/my_baseline_train.py

# 替换 UndistortViT 为标准 ViT
model = dict(
    type='Egocentric3DPoseEstimator',
    backbone=dict(
        type='ViT',  # 使用标准ViT，不做鱼眼去畸变
        img_size=(256, 256),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        # 移除 fisheye2sphere_configs
    ),
    keypoint_head=dict(
        type='Heatmap3DNet',
        # ... 其他配置保持不变
    ),
)
```

---

## 📊 训练完成后测试

```bash
# 使用训练好的模型推理
python tools/test.py \
    configs/baseline/my_baseline_train.py \
    work_dirs/baseline_fullbody/latest.pth \
    --eval mpjpe
```

---

## 📚 下一步（可选）

1. **如果要训练手部模型**：
   - 需要手部关键点标注（双手各21个点）
   - 使用 `configs/egofullbody/egohand/` 下的配置
   - 数据准备类似，但需要手部边界框

2. **如果要用扩散模型精炼**：
   - 先训练好单帧模型
   - 生成大量预测结果作为扩散模型输入
   - 使用 `configs/diffusion/` 下的配置训练

---

## 🎯 总结Checklist

- [ ] 安装 smplx 库: `pip install smplx`
- [ ] 下载 SMPLX 模型文件
- [ ] 创建数据转换脚本 `scripts/prepare_baseline_data.py`
- [ ] 回答上面的5个关键问题
- [ ] 根据你的相机类型调整关节映射 `SMPLX_TO_MO2CAP2`
- [ ] 运行脚本生成 `train_annotations.pkl`
- [ ] 准备相机参数文件（如果是鱼眼）
- [ ] 创建训练配置 `configs/baseline/my_baseline_train.py`
- [ ] 下载预训练ViT权重
- [ ] 测试数据加载
- [ ] 开始训练！

---

需要我帮你：
1. 调整SMPLX关节映射？
2. 编写非鱼眼相机的配置？
3. 创建手部训练的脚本？
