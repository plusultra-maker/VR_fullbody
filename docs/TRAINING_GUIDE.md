# 训练配置完整指南

## 📋 目录
1. 代码框架结构
2. 数据准备
3. 创建自定义数据集
4. 配置文件设置
5. 训练流程

---

## 1. 代码框架结构

### 整体架构 (3层)
```
Dataset (数据层) → 加载图片和标注
    ↓
Pipeline (预处理层) → 图像变换、增强
    ↓
Model (模型层) → FisheyeViT训练
```

### 目录结构
```
VR_fullbody/
├── mmpose/
│   ├── datasets/
│   │   └── datasets/egocentric/     # 数据集类
│   │       ├── renderpeople_mixamo_dataset.py  # 示例
│   │       └── custom_dataset.py    # 【你要创建的】
│   ├── models/                       # 模型定义
│   └── core/                         # 训练核心
├── configs/                          # 配置文件
│   └── egofullbody/
│       └── custom/
│           └── train_config.py      # 【你要创建的】
├── tools/
│   ├── train.py                     # 训练脚本
│   └── test.py                      # 测试脚本
└── scripts/
    └── prepare_data.py              # 【你要创建的】
```

---

## 2. 数据准备

### 你的数据格式
```
your_dataset/
├── images/
│   ├── frame_0001.jpg
│   ├── frame_0002.jpg
│   └── ...
└── smplx_params/
    ├── frame_0001.npz
    ├── frame_0002.npz
    └── ...
```

### NPZ文件应包含的字段
```python
{
    'body_pose': (21, 3),        # 身体姿态 (轴角)
    'betas': (10,),              # 形状参数
    'global_orient': (3,),       # 全局旋转
    'transl': (3,),              # 全局平移
    # 可选:
    'left_hand_pose': (15,),     # 左手
    'right_hand_pose': (15,),    # 右手
}
```

### 需要准备的额外文件

#### A. 相机参数 (fisheye_camera.json)
```json
{
    "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
    "dist_coeffs": [k1, k2, p1, p2],
    "image_width": 1280,
    "image_height": 1024
}
```

#### B. 标注文件 (train.pkl)
目标格式:
```python
{
    'data_list': [
        {
            'img_path': 'relative/path/image.jpg',
            'keypoints_3d': array(N, 3),  # 3D关键点
            'keypoints_3d_visible': array(N,),
            'smplx_params': {...},
        },
        ...
    ]
}
```

---

## 3. 关键步骤概览

### 步骤1: SMPLX参数 → 3D关键点
```python
import smplx
import torch

# 加载SMPLX模型
smplx_model = smplx.create(
    model_path='human_models',
    model_type='smplx',
    gender='neutral'
)

# 转换
npz_data = np.load('frame_0001.npz')
output = smplx_model(
    body_pose=torch.tensor(npz_data['body_pose']),
    betas=torch.tensor(npz_data['betas']),
    global_orient=torch.tensor(npz_data['global_orient']),
    transl=torch.tensor(npz_data['transl'])
)
joints_3d = output.joints.detach().numpy()  # (N, 3)
```

### 步骤2: 生成PKL标注文件
创建脚本: `scripts/prepare_dataset.py`
```python
import pickle
import glob
import numpy as np
from tqdm import tqdm

def create_annotation():
    data_list = []
    image_files = sorted(glob.glob('images/*.jpg'))
    
    for img_path in tqdm(image_files):
        base_name = os.path.basename(img_path).replace('.jpg', '.npz')
        npz_path = f'smplx_params/{base_name}'
        
        # 加载SMPLX参数
        smplx_data = np.load(npz_path)
        
        # 转换为关键点 (需要实现)
        joints_3d = convert_smplx_to_joints(smplx_data)
        
        data_list.append({
            'img_path': img_path,
            'keypoints_3d': joints_3d,
            'keypoints_3d_visible': np.ones(len(joints_3d)),
        })
    
    with open('train.pkl', 'wb') as f:
        pickle.dump({'data_list': data_list}, f)
```

### 步骤3: 创建Dataset类
文件: `mmpose/datasets/datasets/egocentric/custom_dataset.py`
```python
from torch.utils.data import Dataset
from ....builder import DATASETS

@DATASETS.register_module()
class CustomDataset(Dataset):
    def __init__(self, ann_file, img_prefix, data_cfg, pipeline):
        self.data_info = self.load_annotations(ann_file)
        # ...
    
    def __getitem__(self, idx):
        data = self.data_info[idx]
        result = {
            'image_file': data['img_path'],
            'keypoints_3d': data['keypoints_3d'],
            # ...
        }
        return self.pipeline(result)
```

### 步骤4: 配置文件
文件: `configs/egofullbody/custom/train_config.py`
```python
# 路径配置
dataset_root = '/path/to/your/dataset'
ann_file = 'train.pkl'

# 模型配置
model = dict(
    type='Pose3dDetectorWithFisheye',
    backbone=dict(type='FisheyeViT', ...),
    # ...
)

# 数据配置
data = dict(
    train=dict(
        type='CustomDataset',
        ann_file=ann_file,
        img_prefix=dataset_root,
        # ...
    )
)
```

### 步骤5: 开始训练
```bash
conda activate VR_egowholemocap
python tools/train.py configs/egofullbody/custom/train_config.py
```

---

## 4. 重要注意事项

### ⚠️ 必须回答的问题:

1. **图片类型**: 
   - 是fisheye相机拍的吗？
   - 图片分辨率是多少？

2. **相机参数**:
   - 有相机标定参数吗？
   - 相机内参、畸变系数

3. **坐标系**:
   - SMPLX在哪个坐标系？(世界/相机)
   - 关键点需要什么坐标系？

4. **关键点数量**:
   - 只要身体(15个)还是包含手部？

---

## 5. 下一步操作

### 现在需要:

1. **回答上面的问题** (关于相机、坐标系等)

2. **准备SMPLX模型**
   ```bash
   # 下载SMPLX模型文件
   mkdir -p human_models/smplx
   # 将模型文件放入该目录
   ```

3. **创建数据转换脚本**
   - 我会帮你写具体的代码
   - 根据你的数据格式调整

4. **测试数据加载**
   - 先加载几个样本验证
   - 确保数据格式正确

5. **配置训练并开始**

---

## 快速检查清单

- [ ] 确认图片是fisheye格式
- [ ] 获取相机标定参数
- [ ] 确认SMPLX坐标系
- [ ] 下载SMPLX模型文件
- [ ] 创建数据转换脚本
- [ ] 生成PKL标注文件
- [ ] 创建Dataset类
- [ ] 配置训练文件
- [ ] 测试数据加载
- [ ] 开始训练

---

需要我帮你从哪一步开始详细操作？
