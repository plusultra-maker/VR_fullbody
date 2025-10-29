# EgoWholeMocap 核心代码结构分析

## 🎯 核心设计概述

这个项目是基于 **MMPose 0.x 框架**构建的，主要创新在于：
1. **FisheyeViT** - 处理fisheye图像的ViT backbone
2. **UndistortPatch** - fisheye去畸变的几何变换
3. **Heatmap3DNet** - 3D热图预测head
4. **Egocentric数据处理pipeline**

---

## 📂 核心代码文件分类

### 🔴 【核心创新 - 必须理解】

#### 1. 模型架构 (mmpose/models/egocentric/)
```
mmpose/models/egocentric/
├── egocentric_3d_pose.py          ⭐⭐⭐ 核心检测器类
│   └── class Egocentric3DPoseEstimator  # 整合backbone+head
│
├── undistort_vit.py               ⭐⭐⭐ FisheyeViT backbone
│   └── class UndistortViT              # 论文核心网络
│
├── heatmap_3d_net.py              ⭐⭐⭐ 3D热图预测head
│   └── class Heatmap3DNet              # 从特征预测3D heatmap
│
└── undistort_transformer/
    └── undistort_patch.py         ⭐⭐⭐ Fisheye几何变换
        └── class UndistortPatch        # 将fisheye转为正常patch
```

**作用说明**:
- `Egocentric3DPoseEstimator`: 顶层检测器，组合backbone和head
- `UndistortViT`: FisheyeViT主干网络，处理畸变图像
- `Heatmap3DNet`: 预测3D体素热图
- `UndistortPatch`: 将fisheye图像去畸变为多个patch

#### 2. 数据处理 (mmpose/datasets/)
```
mmpose/datasets/pipelines/
├── ego_transform.py               ⭐⭐ Egocentric数据增强
│   ├── CropCircle                      # 裁剪fisheye圆形区域
│   ├── Generate2DPose                  # 3D→2D投影
│   ├── CropImage                       # 裁剪图像
│   ├── ResizeImage                     # 调整大小
│   └── ToTensor / NormalizeTensor      # 转换和归一化
│
mmpose/datasets/datasets/egocentric/
├── renderpeople_mixamo_dataset.py ⭐⭐ 训练数据集示例
│   └── class RenderpeopleMixamoDataset
│
└── mocap_studio_dataset.py        ⭐ 测试数据集示例
    └── class MocapStudioDataset
```

**作用说明**:
- Pipeline负责图像预处理（裁剪、去畸变、归一化等）
- Dataset负责加载数据和标注

---

### 🟡 【辅助模块 - 可选修改】

#### 3. 手部姿态估计 (mmpose/models/ego_hand_pose_estimation/)
```
mmpose/models/ego_hand_pose_estimation/
├── ego_hand_pose.py               手部检测和姿态估计
├── hands4whole_model.py           hands4whole模型集成
└── nets/                          手部网络结构
```
**说明**: 如果只关注身体姿态，可以不修改这部分

#### 4. Diffusion模块 (mmpose/models/diffusion_mdm/)
```
mmpose/models/diffusion_mdm/       运动扩散模型（后处理）
```
**说明**: 用于运动平滑和细化，不影响单帧预测

---

### 🟢 【基础设施 - 通常不修改】

#### 5. MMPose基础组件
```
mmpose/models/
├── backbones/vit.py               标准ViT实现
├── detectors/base.py              基础检测器类
├── builder.py                     模型构建器
└── registry.py                    模型注册表

mmpose/core/
├── evaluation/                    评估指标
├── camera/                        相机模型
└── post_processing/               后处理
```

---

## 🎨 如何基于现有Pipeline进行修改

### 方案1: 修改现有模型（小改动）

如果只是**微调**网络结构：

#### 修改Backbone
```python
# 复制并修改
cp mmpose/models/egocentric/undistort_vit.py \
   mmpose/models/egocentric/undistort_vit_v2.py

# 在 undistort_vit_v2.py 中修改 UndistortViT 类
class UndistortViTV2(UndistortViT):
    def __init__(self, ...):
        super().__init__(...)
        # 添加你的修改
        self.custom_layer = nn.Linear(768, 768)
    
    def forward(self, x):
        x = super().forward(x)
        # 添加你的处理
        x = self.custom_layer(x)
        return x
```

#### 修改Head
```python
# 复制并修改
cp mmpose/models/egocentric/heatmap_3d_net.py \
   mmpose/models/egocentric/heatmap_3d_net_v2.py

# 修改预测头
class Heatmap3DNetV2(Heatmap3DNet):
    # 添加你的修改
    pass
```

#### 注册新模型
```python
# 在 mmpose/models/egocentric/__init__.py 中添加
from .undistort_vit_v2 import UndistortViTV2
from .heatmap_3d_net_v2 import Heatmap3DNetV2

__all__ = [..., 'UndistortViTV2', 'Heatmap3DNetV2']
```

#### 配置文件使用
```python
# configs/egofullbody/custom/my_config.py
model = dict(
    type='Egocentric3DPoseEstimator',
    backbone=dict(
        type='UndistortViTV2',  # 使用你的新backbone
        # ...
    ),
    keypoint_head=dict(
        type='Heatmap3DNetV2',  # 使用你的新head
        # ...
    ),
)
```

---

### 方案2: 创建全新Pipeline（大改动）

如果要**完全重新设计**：

#### Step 1: 创建新的Detector
```python
# mmpose/models/egocentric/my_custom_detector.py
from ..builder import POSENETS
from .egocentric_3d_pose import Egocentric3DPoseEstimator

@POSENETS.register_module()
class MyCustomDetector(Egocentric3DPoseEstimator):
    """你的自定义检测器"""
    
    def __init__(self, backbone, neck=None, head=None, ...):
        super().__init__(backbone, neck=neck, keypoint_head=head, ...)
        # 添加你的自定义组件
        
    def forward(self, img, ...):
        # 实现你的forward逻辑
        features = self.backbone(img)
        if self.with_neck:
            features = self.neck(features)
        output = self.keypoint_head(features)
        return output
```

#### Step 2: 创建新的Dataset
```python
# mmpose/datasets/datasets/egocentric/my_dataset.py
from ....builder import DATASETS
from .renderpeople_mixamo_dataset import RenderpeopleMixamoDataset

@DATASETS.register_module()
class MyCustomDataset(RenderpeopleMixamoDataset):
    """你的自定义数据集"""
    
    def prepare_data(self, idx):
        # 按你的数据格式准备数据
        result = super().prepare_data(idx)
        # 添加自定义字段
        return result
```

#### Step 3: 创建新的Pipeline Transform
```python
# mmpose/datasets/pipelines/my_transform.py
from ..builder import PIPELINES

@PIPELINES.register_module()
class MyCustomTransform:
    """你的自定义数据变换"""
    
    def __init__(self, param1, param2):
        self.param1 = param1
        self.param2 = param2
    
    def __call__(self, results):
        # 实现你的变换
        img = results['img']
        # ... 处理 ...
        results['img'] = processed_img
        return results
```

---

## 📋 修改清单模板

### 如果要修改网络结构：

**需要复制和修改的文件**:
```
✅ mmpose/models/egocentric/undistort_vit.py      → my_backbone.py
✅ mmpose/models/egocentric/heatmap_3d_net.py     → my_head.py
✅ mmpose/models/egocentric/__init__.py           → 添加注册
✅ configs/egofullbody/custom/                    → 新配置文件
```

**不需要修改的文件**:
```
❌ mmpose/models/egocentric/egocentric_3d_pose.py (除非改检测器逻辑)
❌ mmpose/models/egocentric/undistort_transformer/ (除非改几何变换)
❌ mmpose/core/                                    (评估、后处理等)
❌ mmpose/apis/                                    (训练、测试接口)
```

### 如果要修改数据格式：

**需要复制和修改的文件**:
```
✅ mmpose/datasets/datasets/egocentric/renderpeople_mixamo_dataset.py → my_dataset.py
✅ mmpose/datasets/pipelines/ego_transform.py     → my_pipeline.py (可选)
✅ mmpose/datasets/datasets/egocentric/__init__.py → 添加注册
✅ scripts/                                        → 数据预处理脚本
```

**不需要修改的文件**:
```
❌ mmpose/datasets/builder.py                     (数据集构建器)
❌ mmpose/datasets/pipelines/shared_transform.py  (通用变换)
```

---

## 🔧 关键API说明

### 1. Backbone必须实现
```python
class MyBackbone(nn.Module):
    def init_weights(self, pretrained):
        """加载预训练权重"""
        pass
    
    def forward(self, x):
        """返回特征图 (B, C, H, W) or (B, N, C)"""
        return features
```

### 2. Head必须实现
```python
class MyHead(nn.Module):
    def init_weights(self):
        """初始化权重"""
        pass
    
    def forward(self, x):
        """返回预测结果"""
        return predictions
    
    def get_loss(self, output, target, target_weight):
        """计算loss"""
        return losses
    
    def get_accuracy(self, output, target, target_weight):
        """计算准确率"""
        return acc, avg_acc
```

### 3. Dataset必须实现
```python
class MyDataset(Dataset):
    def __len__(self):
        return len(self.data_info)
    
    def __getitem__(self, idx):
        result = self.prepare_data(idx)
        result['ann_info'] = self.ann_info
        return self.pipeline(result)
    
    def evaluate(self, outputs, res_folder, metric):
        """评估函数"""
        return results_dict
```

---

## 🚀 推荐修改流程

### 对于初次修改（推荐）：

1. **从配置文件开始**
   - 复制一个现有配置
   - 修改路径和参数
   - 测试是否能运行

2. **如需修改网络**
   - 复制 `undistort_vit.py` → `my_vit.py`
   - 在新文件中修改
   - 注册到 `__init__.py`
   - 在配置中使用

3. **如需修改数据**
   - 复制 `renderpeople_mixamo_dataset.py` → `my_dataset.py`
   - 修改 `prepare_data()` 方法
   - 注册并在配置中使用

### 对于大规模修改：

1. **创建新的子目录**
   ```
   mmpose/models/my_project/
   ├── __init__.py
   ├── my_backbone.py
   ├── my_head.py
   └── my_detector.py
   ```

2. **保持接口一致**
   - 继承自现有基类
   - 实现必要的方法

3. **独立配置文件**
   ```
   configs/my_project/
   └── my_config.py
   ```

---

## 💡 最佳实践

1. **不要直接修改原始文件** - 总是创建副本
2. **保持模块化** - 每个修改应该是独立的模块
3. **使用继承** - 继承现有类以复用代码
4. **测试驱动** - 先写简单测试确保能运行
5. **版本控制** - 用git管理你的修改

---

需要我帮你具体实现某个修改吗？
