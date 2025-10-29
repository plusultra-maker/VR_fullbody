# BEDLAM Dual-View Implementation Plan (双视角实施计划)

**项目名称**: bedlam_dual  
**日期**: 2025-10-18  
**目标**: 构建支持POV+3rd双视角输入的数据集和模型  

---

## 📋 目录

1. [总体架构](#1-总体架构)
2. [阶段一：数据集构建](#2-阶段一数据集构建)
3. [阶段二：模型改造](#3-阶段二模型改造)
4. [文件清单](#4-文件清单)

---

## 1. 总体架构

### 1.1 数据流程

```
原始数据 (POV + 3rd images + SMPLX NPZ)
    ↓
预处理脚本 (preprocess_bedlam_dual_data.py)
    ↓
PKL文件 (包含双视角图片路径 + 3D关节)
    ↓
Dataset类 (BedlamDualViewDataset)
    ↓
Pipeline (加载两张图片，应用变换)
    ↓
模型 (DualViewEgocentric3DPoseEstimator)
    ↓
输出 (SMPLX参数)
```

### 1.2 模型架构 (基于README描述)

```
输入: POV Image (1024×1024) + 3rd Image (1280×720, 16:9 ratio) ✅ VERIFIED
            ↓                                ↓

┌─────────────────────────┐      ┌─────────────────────────┐
│  Egocentric Stream      │      │  Third-Person Stream    │
├─────────────────────────┤      ├─────────────────────────┤
│ Fisheye Undistortion    │      │ Standard Resize         │
│         ↓               │      │         ↓               │
│ ViT_ego (trainable)     │      │ ViT_3rd (original ViT, trainable)      │
│         ↓               │      │         ↓               │
│ T'_ego (ego tokens)     │      │ T'_3rd + T'_task        │
└─────────────────────────┘      └─────────────────────────┘
            ↓                                ↓
            └────────────┬───────────────────┘
                         ↓
            ┌────────────────────────────┐
            │  Cross-View Fusion         │
            │  (3-layer Transformer)     │
            │                            │
            │  Input: [T'_ego, T'_3rd,   │
            │         T'_task]           │
            │         ↓                  │
            │  Output: T''_task          │
            └────────────────────────────┘
                         ↓
            ┌────────────────────────────┐
            │  Parameter Regression Head │
            │  (MLP)                     │
            │         ↓                  │
            │  SMPLX Parameters          │
            └────────────────────────────┘
```

---

## 2. 阶段一：数据集构建

### 2.1 需要创建的文件

#### 📄 文件1: 预处理脚本
**路径**: `scripts/dataset_preprocess/preprocess_bedlam_dual_data.py`

**功能**:
- 扫描POV和3rd两个图片文件夹
- 验证图片配对关系 (seq_XXXXXX_frame_YYYY)
- 加载SMPLX NPZ标注
- 使用SMPLX模型前向传播获取3D关节
- 生成PKL文件

**参考**: `preprocess_my_bedlam_data.py`

**修改点**:
```python
# 原始版本
{
    'img_path': 'seq_000000_frame_0002_ego.png',
    'mo2cap2_local_joints': (15, 3),
    # ...
}

# 双视角版本 ✅ VERIFIED
{
    'pov_img_path': 'seq_000000_frame_0002_ego.png',   # POV图片 (1024×1024)
    '3rd_img_path': 'seq_000000_frame_0002_3rd.png',   # 3rd图片 (1280×720)
    'smplx_params': {  # ✅ VERIFIED from NPZ GT files
        'betas': (10,),           # body shape from npz['betas']
        'body_pose': (63,),       # extracted from npz['poses'][:, 0:63]
        'global_orient': (3,),    # from npz['global_ori']
        'transl': (3,),           # from npz['trans']
        'left_hand_pose': (45,),  # extracted from npz['poses'][:, 63:108]
        'right_hand_pose': (45,), # extracted from npz['poses'][:, 108:153]
    },
    'mo2cap2_local_joints': (15, 3),  # also use for calculate loss and evaluation and comparison with prior methods
    # ...
}
```

#### 📄 文件2: Dataset类
**路径**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`

**功能**:
- 加载PKL标注
- 实现`prepare_data()`: 返回双图片路径
- 实现`evaluate()`: 评估函数

**参考**: `my_bedlam_ego_dataset.py`

**修改点**:
```python
def prepare_data(self, idx):
    data = self.data_info[idx]
    result = {
        'pov_image_file': os.path.join(self.pov_img_prefix, data['pov_img_path']),
        'third_image_file': os.path.join(self.third_img_prefix, data['3rd_img_path']),
        'keypoints_3d': data['mo2cap2_local_joints'],
        # ...
    }
    return result
```

#### 📄 文件3: Dataset注册
**路径**: `mmpose/datasets/datasets/egocentric/__init__.py`

**修改**: 添加新Dataset的导入

```python
from .bedlam_dual_view_dataset import BedlamDualViewDataset

__all__ = [
    # ... 原有的
    'BedlamDualViewDataset',
]
```

#### 📄 文件4: Pipeline变换 (需要扩展) 
**路径**: `mmpose/datasets/pipelines/egocentric_transform.py`

**功能**: 
- 扩展现有transform支持双图片
- 新增: `LoadDualImageFromFile` (加载两张图片)
- 新增: `Generate2DPoseDual` (为两张图分别生成2D投影)
- 修改: `CropCircle`, `ResizeImage` 等支持双图

**Pipeline处理策略 ✅ VERIFIED**:
- **POV stream (1024×1024 fisheye)**:
  - CropCircle → 裁剪鱼眼圆形ROI
  - FisheyeUndistortion → 鱼眼畸变矫正
  - Resize(256, 256) → 统一尺寸
  - Normalize → ImageNet标准化
  
- **3rd stream (1280×720 wide-angle)**:
  - Resize(256, 256) → 直接resize到统一尺寸（无畸变矫正）
  - Normalize → ImageNet标准化
  
- **关键点**: 两个stream最终都输出256×256，保证ViT的patch数量一致，从而tokens维度可以concatenate

**参考**: 现有的单图pipeline的鱼眼处理和fisheyeVit部分

#### 📄 文件5: Models 添加和修改 ✅ CLARIFIED

**模型结构决策**:
根据现有codebase分析，需要创建以下新文件：

1. **`mmpose/models/backbones/vit_with_task_tokens.py`** (新建)
   - 基于: `mmpose/models/backbones/vit.py` 的 `VisionTransformer`
   - 功能: 标准ViT + 可学习的task tokens
   - 用于: 3rd view stream

2. **`mmpose/models/necks/cross_view_fusion.py`** (新建)
   - 基于: PyTorch `nn.TransformerEncoder`
   - 功能: 3层Transformer融合双视角特征
   - 输入: [T'_ego, T'_3rd, T'_task]
   - 输出: T''_task

3. **`mmpose/models/heads/smplx_regression_head.py`** (新建)
   - 基于: `mmpose/models/heads/topdown_heatmap_simple_head.py` (MLP结构)
   - 功能: 从task tokens回归SMPLX参数
   - 输出: 169维 (body_pose(63) + betas(10) + orient(3) + transl(3) + hands(90))

4. **`mmpose/models/detectors/dual_view_pose.py`** (新建)
   - 基于: `mmpose/models/detectors/top_down.py`
   - 功能: 整合所有模块的顶层检测器
   - 复用: POV backbone直接使用`UndistortViT` (无需修改)

**复用策略**:
- ✅ POV backbone: 直接复用 `mmpose/models/egocentric/undistort_vit.py` 的 `UndistortViT`
- ✅ 基础ViT: 继承 `mmpose/models/backbones/vit.py` 的 `VisionTransformer`
- ✅ 检测器框架: 继承 `mmpose/models/detectors/base.py` 的 `BasePose`

#### 📄 文件6: 训练配置
**路径**: `configs/egofullbody/bedlam_dual_view_train.py`

**功能**: 配置双视角训练

**参考**: `my_bedlam_ego_train.py`

**关键修改**:
```python
data_cfg = dict(
    # ... 原有配置
    use_dual_view=True,  # 启用双视角
)

train_pipeline = [
    dict(type='LoadDualImageFromFile'),  # 加载双图
    dict(type='Generate2DPoseDual', ...),  # 双图2D投影
    # ... POV图变换
    dict(type='CropCircle', img_h=1024, img_w=1024, view='pov'),
    # ... 3rd图变换  
    dict(type='CropCircle', img_h=1024, img_w=1024, view='3rd'),
    # ...
]

data = dict(
    train=dict(
        type='BedlamDualViewDataset',
        ann_file='data/bedlam_dual/annotations/train.pkl',
        pov_img_prefix='data/bedlam_dual/images_pov',
        third_img_prefix='data/bedlam_dual/images_3rd',
        # ...
    ),
)
```

### 2.2 可以复用的文件 (不需要修改)

✅ **SMPLX模型加载**
- `human_models/smplx/` (模型文件)
- SMPLX前向传播逻辑 (在预处理脚本中)

✅ **相机参数**
- `mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json`
- POV图使用鱼眼相机参数
- 3rd图使用标准相机 (或相同参数，待确认)

✅ **关节定义**
- Mo2Cap2 15关节
- SMPLX 127关节映射

✅ **基础工具**
- `mmpose/core/evaluation/pose3d_eval.py` (评估函数)
- `mmpose/datasets/builder.py` (Dataset构建器)

### 2.3 数据预处理步骤

#### Step 1: 准备数据目录

```bash
# 创建数据根目录
mkdir -p data/bedlam_dual/annotations

# 创建软链接到图片文件夹
ln -s ~/images/gendered_0_499/image_part1_0_499_pov data/bedlam_dual/images_pov
ln -s ~/images/gendered_0_499/image_part1_0_499_3rd_flat data/bedlam_dual/images_3rd
```

#### Step 2: 运行预处理脚本

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_data.py \
    --pov_img_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --third_img_dir ~/images/gendered_0_499/image_part1_0_499_3rd_flat \
    --smplx_dir ~/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/bedlam_dual/annotations/all_data.pkl
```

**预期输出**:
```
📊 Found 31,291 POV images
📊 Found 31,291 3rd images
✅ Perfect match: 31,291 pairs
🔄 Processing frames...
✅ Saved to: data/bedlam_dual/annotations/all_data.pkl
```

#### Step 3: 数据分割

```bash
python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
    --input_pkl data/bedlam_dual/annotations/all_data.pkl \
    --output_dir data/bedlam_dual/annotations \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1
```

**输出**:
```
data/bedlam_dual/annotations/
├── train.pkl  (25,032 pairs)
├── val.pkl    (3,129 pairs)
└── test.pkl   (3,130 pairs)
```

---

## 3. 阶段二：模型改造

### 3.1 基于现有代码的模块复用策略

#### ✅ 可直接复用的模块

**1. POV Backbone (FisheyeViT)**
- **文件**: `mmpose/models/egocentric/undistort_vit.py` 
- **类**: `UndistortViT`
- **功能**: 鱼眼畸变矫正 + ViT编码
- **修改**: ❌ **无需修改**，直接复用
- **输出**: `T'_ego` - ego image tokens (B, N_patches, embed_dim)

**2. 3rd Backbone (Standard ViT + Task Tokens)**
- **基础文件**: `mmpose/models/backbones/vit.py`
- **类**: `VisionTransformer`
- **修改**: ✅ **需要扩展** - 添加task tokens支持
- **新类名**: `VisionTransformerWithTaskTokens`
- **输出**: `T'_3rd` (image tokens) + `T'_task` (task tokens)

**3. Transformer融合模块**
- **参考**: PyTorch `nn.TransformerEncoder`
- **修改**: ✅ **新建简单包装类**
- **层数**: 3层
- **输入**: [T'_ego, T'_3rd, T'_task] concatenated
- **输出**: T''_task (fused task tokens)

**4. SMPLX回归头**
- **参考**: `mmpose/models/heads/topdown_heatmap_simple_head.py`
- **修改**: ✅ **新建MLP head**
- **输入**: T''_task
- **输出**: SMPLX parameters (229维)

---

### 3.2 需要创建/修改的文件详解

#### 📄 文件1: 带Task Tokens的标准ViT
**路径**: `mmpose/models/backbones/vit_with_task_tokens.py`

**功能**: 
- 标准ViT处理3rd图片（无鱼眼畸变矫正）
- 添加可学习的task tokens
- 与image patches一起输入ViT

**基于**: `mmpose/models/backbones/vit.py` 的 `VisionTransformer`

**核心修改**:
```python
import torch
import torch.nn as nn
from ..builder import BACKBONES
from .vit import VisionTransformer

@BACKBONES.register_module()
class VisionTransformerWithTaskTokens(VisionTransformer):
    """
    标准ViT + Task Tokens for 3rd person view
    
    基于论文: 复用VisionTransformer，添加task tokens
    - 3rd视角不需要鱼眼畸变矫正，使用标准ViT
    - 添加可学习的task tokens作为查询向量
    - Task tokens通过self-attention从image tokens中提取姿态信息
    """
    
    def __init__(self,
                 num_task_tokens=6,     # Task tokens数量
                 **kwargs):
        super().__init__(**kwargs)
        self.num_task_tokens = num_task_tokens
        
        # 初始化可学习的task tokens
        self.task_tokens = nn.Parameter(
            torch.zeros(1, num_task_tokens, self.embed_dim)
        )
        nn.init.normal_(self.task_tokens, std=0.02)
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - 3rd视角图片
        
        Returns:
            image_tokens: (B, N_patches, embed_dim) - T'_3rd
            task_tokens: (B, num_task_tokens, embed_dim) - T'_task
        """
        B = x.shape[0]
        
        # 1. Patch Embedding (继承自VisionTransformer)
        x = self.patch_embed(x)  # (B, N_patches, embed_dim)
        
        # 2. 添加cls token和position embedding
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.drop_after_pos(x)
        
        # 3. 拼接task tokens
        task_tokens = self.task_tokens.expand(B, -1, -1)
        x = torch.cat([x, task_tokens], dim=1)  # (B, 1+N_patches+N_task, D)
        
        # 4. Transformer blocks (self-attention让task tokens提取信息)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        
        # 5. 分离image tokens和task tokens
        n_patches = self.patch_embed.num_patches + 1  # +1 for cls
        image_tokens = x[:, :n_patches, :]        # T'_3rd (包含cls)
        task_tokens = x[:, n_patches:, :]          # T'_task
        
        return image_tokens, task_tokens
```

**关键点**:
- ✅ 继承 `VisionTransformer`，复用patch embedding和transformer blocks
- ✅ 添加可学习的 `task_tokens` 参数
- ✅ 返回分离的image tokens和task tokens

---

#### 📄 文件2: 跨视角融合模块
**路径**: `mmpose/models/egocentric/cross_view_fusion.py`

**功能**: 
- 3层Transformer融合双视角特征
- 输入: [T'_ego, T'_3rd, T'_task]
- 输出: T''_task (融合后的task tokens)

**基于**: PyTorch `nn.TransformerEncoder`

**完整实现**:
```python
import torch
import torch.nn as nn
from ..builder import NECKS

@NECKS.register_module()
class CrossViewFusion(nn.Module):
    """
    跨视角融合模块
    
    使用3层Transformer融合ego和3rd视角的tokens
    - 输入: ego_tokens (T'_ego) + third_tokens (T'_3rd) + task_tokens (T'_task)
    - 输出: fused_task_tokens (T''_task)
    
    设计:
    - 轻量级: 仅3层Transformer
    - Task tokens作为query，从两个视角的image tokens中提取互补信息
    """
    
    def __init__(self,
                 embed_dim=768,
                 num_layers=3,
                 num_heads=12,
                 mlp_ratio=4.0,
                 dropout=0.1):
        super().__init__()
        
        # 3层Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
    
    def forward(self, ego_tokens, third_tokens, task_tokens):
        """
        Args:
            ego_tokens: (B, N_ego, D) - POV视角的image tokens
            third_tokens: (B, N_3rd, D) - 3rd视角的image tokens
            task_tokens: (B, N_task, D) - Task tokens
        
        Returns:
            fused_task_tokens: (B, N_task, D) - 融合后的task tokens
        """
        # 1. Concatenate所有tokens
        # [ego_tokens | third_tokens | task_tokens]
        all_tokens = torch.cat([ego_tokens, third_tokens, task_tokens], dim=1)
        # Shape: (B, N_ego + N_3rd + N_task, D)
        
        # 2. Transformer融合
        fused = self.transformer(all_tokens)
        
        # 3. 提取融合后的task tokens（最后N_task个）
        n_task = task_tokens.shape[1]
        fused_task_tokens = fused[:, -n_task:, :]
        
        return fused_task_tokens
```

**关键点**:
- ✅ 使用PyTorch原生 `TransformerEncoder`
- ✅ 仅3层，轻量级设计
- ✅ Task tokens放在序列末尾，融合后提取

---

#### 📄 文件3: SMPLX参数回归头
**路径**: `mmpose/models/heads/smplx_regression_head.py`

**功能**: 
- MLP回归SMPLX参数
- 输入: T''_task (融合后的task tokens)
- 输出: SMPLX parameters

**基于**: `mmpose/models/heads/topdown_heatmap_simple_head.py` (MLP结构)

**完整实现**:
```python
import torch
import torch.nn as nn
from ..builder import HEADS

@HEADS.register_module()
class SMPLXRegressionHead(nn.Module):
    """
    SMPLX参数回归头
    
    从融合的task tokens直接回归SMPLX参数
    - 输入: fused_task_tokens (B, N_task, D)
    - 输出: SMPLX parameters (B, 229)
    
    SMPLX参数组成:
    - body_pose: 63 (21 joints × 3)
    - betas: 10 (body shape)
    - global_orient: 3 (root rotation)
    - transl: 3 (root translation)
    - left_hand_pose: 45 (15 joints × 3)
    - right_hand_pose: 45 (15 joints × 3)
    - jaw_pose: 3
    - leye_pose: 3
    - reye_pose: 3
    - expression: 10
    -------------------
    Total: 188 (简化版可只用前169维)
    """
    
    def __init__(self,
                 input_dim=768,
                 hidden_dim=1024,
                 output_dim=169,  # body_pose(63)+betas(10)+orient(3)+transl(3)+hands(90)
                 num_layers=2,
                 dropout=0.1):
        super().__init__()
        
        self.output_dim = output_dim
        
        # Token pooling
        self.pooling = nn.AdaptiveAvgPool1d(1)  # Pool over N_task dimension
        
        # MLP Head
        layers = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        # 最后一层输出SMPLX参数
        layers.append(nn.Linear(in_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, fused_task_tokens):
        """
        Args:
            fused_task_tokens: (B, N_task, D)
        
        Returns:
            smplx_params: dict with keys:
                - body_pose: (B, 63)
                - betas: (B, 10)
                - global_orient: (B, 3)
                - transl: (B, 3)
                - left_hand_pose: (B, 45)
                - right_hand_pose: (B, 45)
        """
        B = fused_task_tokens.shape[0]
        
        # 1. Pool task tokens: (B, N_task, D) -> (B, D)
        pooled = fused_task_tokens.mean(dim=1)  # Average pooling
        
        # 2. MLP回归
        params = self.mlp(pooled)  # (B, output_dim)
        
        # 3. 拆分为各个SMPLX参数
        smplx_params = {
            'body_pose': params[:, 0:63],
            'betas': params[:, 63:73],
            'global_orient': params[:, 73:76],
            'transl': params[:, 76:79],
            'left_hand_pose': params[:, 79:124],
            'right_hand_pose': params[:, 124:169],
        }
        
        return smplx_params
    
    def get_loss(self, output, target, target_weight=None):
        """
        计算SMPLX参数的MSE损失
        
        Args:
            output: dict from forward()
            target: dict with same keys
            target_weight: (optional) 各参数的权重
        """
        losses = {}
        total_loss = 0.0
        
        # 默认权重
        if target_weight is None:
            target_weight = {
                'body_pose': 1.0,
                'betas': 0.1,
                'global_orient': 1.0,
                'transl': 1.0,
                'left_hand_pose': 0.5,
                'right_hand_pose': 0.5,
            }
        
        # 计算各参数的MSE Loss
        for key in output.keys():
            if key in target:
                loss = nn.functional.mse_loss(output[key], target[key])
                weight = target_weight.get(key, 1.0)
                losses[f'{key}_loss'] = loss
                total_loss += weight * loss
        
        losses['total_loss'] = total_loss
        return losses
```

**关键点**:
- ✅ Average pooling聚合task tokens
- ✅ 2层MLP回归
- ✅ 输出拆分为各个SMPLX参数
- ✅ 提供加权MSE Loss

---

#### 📄 文件4: 双视角顶层检测器
**路径**: `mmpose/models/detectors/dual_view_pose.py`

**功能**: 
- 整合所有模块
- 实现完整的前向传播和训练流程

**基于**: `mmpose/models/detectors/top_down.py` (TopDown检测器框架)

**完整实现**:
```python
import torch
import torch.nn as nn
from mmpose.core.evaluation import pose_pck_accuracy
from ..builder import POSENETS, build_backbone, build_neck, build_head
from .base import BasePose

@POSENETS.register_module()
class DualViewPose(BasePose):
    """
    双视角姿态估计器
    
    Pipeline:
    1. POV图 → UndistortViT → T'_ego
    2. 3rd图 → ViTWithTaskTokens → T'_3rd, T'_task
    3. [T'_ego, T'_3rd, T'_task] → CrossViewFusion → T''_task
    4. T''_task → SMPLXRegressionHead → SMPLX params
    """
    
    def __init__(self,
                 pov_backbone,      # UndistortViT for POV
                 third_backbone,    # VisionTransformerWithTaskTokens for 3rd
                 fusion_neck,       # CrossViewFusion
                 smplx_head,        # SMPLXRegressionHead
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None):
        super().__init__()
        
        self.pov_backbone = build_backbone(pov_backbone)
        self.third_backbone = build_backbone(third_backbone)
        self.fusion_neck = build_neck(fusion_neck)
        self.smplx_head = build_head(smplx_head)
        
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        
        self.init_weights(pretrained=pretrained)
    
    def init_weights(self, pretrained=None):
        """初始化权重"""
        self.pov_backbone.init_weights(pretrained)
        self.third_backbone.init_weights(pretrained)
        # fusion_neck和smplx_head使用默认初始化
    
    def forward(self, pov_img, third_img, target=None, target_weight=None,
                img_metas=None, return_loss=True, **kwargs):
        """
        前向传播
        
        Args:
            pov_img: (B, 3, H, W) - POV鱼眼图
            third_img: (B, 3, H, W) - 3rd视角图
            target: SMPLX参数GT (训练时)
            return_loss: 是否计算loss
        """
        if return_loss:
            return self.forward_train(pov_img, third_img, target, 
                                     target_weight, img_metas, **kwargs)
        else:
            return self.forward_test(pov_img, third_img, img_metas, **kwargs)
    
    def forward_train(self, pov_img, third_img, target, target_weight, 
                     img_metas, **kwargs):
        """
        训练前向传播
        """
        # 1. POV stream (ego)
        pov_features = self.pov_backbone(pov_img)  # T'_ego
        # UndistortViT输出: (B, N_patches, D)
        
        # 2. 3rd stream
        third_features, task_tokens = self.third_backbone(third_img)
        # T'_3rd: (B, N_patches, D), T'_task: (B, N_task, D)
        
        # 3. Cross-view fusion
        fused_task_tokens = self.fusion_neck(pov_features, third_features, 
                                             task_tokens)
        # T''_task: (B, N_task, D)
        
        # 4. SMPLX regression
        output = self.smplx_head(fused_task_tokens)
        # output: dict with SMPLX params
        
        # 5. 计算loss
        losses = self.smplx_head.get_loss(output, target, target_weight)
        
        return losses
    
    def forward_test(self, pov_img, third_img, img_metas, **kwargs):
        """
        测试前向传播
        """
        # 与训练相同的前向流程
        pov_features = self.pov_backbone(pov_img)
        third_features, task_tokens = self.third_backbone(third_img)
        fused_task_tokens = self.fusion_neck(pov_features, third_features, 
                                             task_tokens)
        output = self.smplx_head(fused_task_tokens)
        
        # 格式化输出
        result = {
            'smplx_params': output,
            'image_paths': [img_meta['image_file'] for img_meta in img_metas],
        }
        
        return result
```

**关键点**:
- ✅ 继承 `BasePose`，符合MMPose框架
- ✅ 使用builder构建各模块（可配置）
- ✅ 分离train和test前向传播
- ✅ 完整的loss计算流程

---

### 3.3 训练配置文件

**路径**: `configs/egofullbody/bedlam_dual_view_train.py`

**基于**: `configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py`

**完整配置**:
```python
# ========== 数据配置 ==========
data_cfg = dict(
    image_size=[256, 256],
    num_joints=15,
    joint_type='mo2cap2',
    camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json',
)

# ========== 模型配置 ==========
model = dict(
    type='DualViewPose',
    
    # POV Backbone: 复用UndistortViT（鱼眼畸变矫正）
    pov_backbone=dict(
        type='UndistortViT',
        img_size=(256, 256),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        fisheye2sphere_configs=dict(
            type='UndistortPatch',
            patch_num_horizontal=16,
            patch_num_vertical=16,
            camera_param_path=data_cfg['camera_param_path']
        )
    ),
    
    # 3rd Backbone: 标准ViT + Task Tokens
    third_backbone=dict(
        type='VisionTransformerWithTaskTokens',
        img_size=(256, 256),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        num_task_tokens=6,  # 可调整
    ),
    
    # 跨视角融合: 3层Transformer
    fusion_neck=dict(
        type='CrossViewFusion',
        embed_dim=768,
        num_layers=3,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
    ),
    
    # SMPLX回归头
    smplx_head=dict(
        type='SMPLXRegressionHead',
        input_dim=768,
        hidden_dim=1024,
        output_dim=169,  # body_pose(63)+betas(10)+orient(3)+transl(3)+hands(90)
        num_layers=2,
        dropout=0.1,
    ),
)

# ========== 数据Pipeline ==========
train_pipeline = [
    # 1. 加载双图
    dict(type='LoadDualImageFromFile'),
    
    # 2. 生成2D投影（鱼眼）
    dict(type='Generate2DPoseDual', 
         fisheye_model_path=data_cfg['camera_param_path']),
    
    # 3. 裁剪鱼眼圆形ROI
    dict(type='CropCircleDual', img_h=1024, img_w=1024),
    
    # 4. Resize
    dict(type='ResizeImageDual', img_h=256, img_w=256),
    
    # 5. 转Tensor
    dict(type='ToTensorDual', device='cpu', img_name='img'),
    
    # 6. 归一化
    dict(type='NormalizeTensorDual',
         mean=[0.485, 0.456, 0.406],
         std=[0.229, 0.224, 0.225],
         img_name='img'),
    
    # 7. 收集字段
    dict(type='CollectDual',
         keys=['img', 'smplx_params'],
         meta_keys=['pov_image_file', 'third_image_file']),
]

# ========== 数据集配置 ==========
data = dict(
    samples_per_gpu=32,
    workers_per_gpu=4,
    
    train=dict(
        type='BedlamDualViewDataset',
        ann_file='data/bedlam_dual/annotations/train.pkl',
        pov_img_prefix='data/bedlam_dual/images_pov',
        third_img_prefix='data/bedlam_dual/images_3rd',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
    ),
    
    val=dict(
        type='BedlamDualViewDataset',
        ann_file='data/bedlam_dual/annotations/val.pkl',
        pov_img_prefix='data/bedlam_dual/images_pov',
        third_img_prefix='data/bedlam_dual/images_3rd',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
    ),
    
    test=dict(
        type='BedlamDualViewDataset',
        ann_file='data/bedlam_dual/annotations/test.pkl',
        pov_img_prefix='data/bedlam_dual/images_pov',
        third_img_prefix='data/bedlam_dual/images_3rd',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
    ),
)

# ========== 优化器配置 ==========
optimizer = dict(
    type='Adam',
    lr=1e-4,
)

optimizer_config = dict(grad_clip=None)

# ========== 学习率调度 ==========
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 12]
)

# ========== 训练配置 ==========
total_epochs = 15
checkpoint_config = dict(interval=1)
evaluation = dict(interval=1, metric='mpjpe', save_best='mpjpe')

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ])

# ========== 运行时配置 ==========
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/bedlam_dual_view'
load_from = None
resume_from = None
workflow = [('train', 1)]
```

**配置说明**:
- ✅ POV backbone直接复用 `UndistortViT`
- ✅ 3rd backbone使用新的 `VisionTransformerWithTaskTokens`
- ✅ 训练目标是SMPLX参数，不是3D关节
- ✅ 使用dual-view pipeline transforms

---

## 4. 文件清单与代码复用关系

### 4.1 阶段一：数据集构建

| 文件 | 类型 | 基于 | 状态 | 优先级 |
|-----|------|-----|------|-------|
| `scripts/dataset_preprocess/preprocess_bedlam_dual_data.py` | 新建 | `preprocess_my_bedlam_data.py` | ✅ 完成 | P0 |
| `scripts/dataset_preprocess/split_bedlam_dual_dataset.py` | 新建 | 标准PKL分割 | ✅ 完成 | P0 |
| `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py` | 新建 | `my_bedlam_ego_dataset.py` | ✅ 完成 | P0 |
| `mmpose/datasets/datasets/egocentric/__init__.py` | 修改 | 添加注册 | ✅ 完成 | P0 |
| `mmpose/datasets/pipelines/ego_transform.py` | 修改 | 扩展dual支持 | ⏳ 待修改 | P1 |
| `configs/egofullbody/bedlam_dual_view_train.py` | 新建 | `undistort_vit_heatmap_3d.py` | ⏳ 待创建 | P1 |

### 4.2 阶段二：模型改造

| 文件 | 类型 | 基于 | 关键修改 | 优先级 |
|-----|------|-----|---------|-------|
| `mmpose/models/backbones/vit_with_task_tokens.py` | 新建 | `vit.py` | +task_tokens参数 | P0 |
| `mmpose/models/egocentric/cross_view_fusion.py` | 新建 | `nn.TransformerEncoder` | 3层fusion | P0 |
| `mmpose/models/heads/smplx_regression_head.py` | 新建 | `topdown_heatmap_simple_head.py` | MLP回归SMPLX | P0 |
| `mmpose/models/detectors/dual_view_pose.py` | 新建 | `top_down.py` | 整合所有模块 | P0 |
| `mmpose/models/backbones/__init__.py` | 修改 | 注册新backbone | 添加import | P0 |
| `mmpose/models/necks/__init__.py` | 修改 | 注册fusion模块 | 添加import | P0 |
| `mmpose/models/heads/__init__.py` | 修改 | 注册新head | 添加import | P0 |
| `mmpose/models/detectors/__init__.py` | 修改 | 注册新检测器 | 添加import | P0 |

### 4.3 可直接复用的文件 (无需修改)

| 文件 | 用途 | 复用方式 |
|-----|------|---------|
| `mmpose/models/egocentric/undistort_vit.py` | POV backbone | 配置中直接引用 |
| `mmpose/models/backbones/vit.py` | ViT基类 | 继承扩展 |
| `mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json` | 相机参数 | POV图使用 |
| `mmpose/core/evaluation/pose3d_eval.py` | MPJPE评估 | 评估脚本调用 |
| `human_models/smplx/SMPLX_*.npz` | SMPLX模型 | 数据预处理使用 |
| `mmpose/models/detectors/base.py` | 检测器基类 | 继承 |

---

## 5. 实施顺序与代码修改清单

### ✅ 已完成：数据预处理 (Day 1)
1. ✅ 创建 `preprocess_bedlam_dual_data.py` (基于`preprocess_my_bedlam_data.py`)
2. ✅ 运行预处理生成PKL (31,291 pairs)
3. ✅ 创建 `split_bedlam_dual_dataset.py`
4. ✅ 分割数据集 (train/val/test)

### ✅ 已完成：Dataset类实现 (Day 1-2)
1. ✅ 创建 `BedlamDualViewDataset` (基于`MyBedlamEgoDataset`)
2. ✅ 注册到 `__init__.py`
3. ✅ 测试加载 (`test_bedlam_dual_dataset.py`)

---

### ⏳ 第三步：Pipeline扩展 (Day 2-3) 【当前任务】

**修改文件**: `mmpose/datasets/pipelines/ego_transform.py`

**需要添加的类** (在文件末尾):
```python
# ============ Dual-View Transforms ============

@PIPELINES.register_module()
class LoadDualImageFromFile:
    """基于LoadImageFromFile，加载两张图"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.1节

@PIPELINES.register_module()
class Generate2DPoseDual:
    """基于Generate2DPose，为两图生成2D投影"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.2节

@PIPELINES.register_module()
class CropCircleDual:
    """基于CropCircle，处理双图"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.3节

@PIPELINES.register_module()
class ResizeImageDual:
    """基于ResizeImage，处理双图"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.4节

@PIPELINES.register_module()
class ToTensorDual:
    """基于ToTensorWithName，处理双图"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.5节

@PIPELINES.register_module()
class NormalizeTensorDual:
    """基于NormalizeTensorWithName，处理双图"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.6节

@PIPELINES.register_module()
class Generate2DPoseConfidenceDual:
    """基于Generate2DPoseConfidence，处理双图"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.7节

@PIPELINES.register_module()
class CollectDual:
    """基于Collect，展开img字典"""
    # 见 docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3.8节
```

**修改文件**: `mmpose/datasets/pipelines/__init__.py`
```python
# 添加dual transforms导入
from .ego_transform import (
    # ... 原有的
    LoadDualImageFromFile,
    Generate2DPoseDual,
    CropCircleDual,
    ResizeImageDual,
    ToTensorDual,
    NormalizeTensorDual,
    Generate2DPoseConfidenceDual,
    CollectDual,
)

__all__ = [
    # ... 原有的
    'LoadDualImageFromFile', 'Generate2DPoseDual',
    'CropCircleDual', 'ResizeImageDual',
    'ToTensorDual', 'NormalizeTensorDual',
    'Generate2DPoseConfidenceDual', 'CollectDual',
]
```

**测试脚本**: `tests/test_datasets/test_bedlam_dual_pipeline.py`

---

### ⏳ 第四步：训练配置文件 (Day 3)

**创建文件**: `configs/egofullbody/bedlam_dual_view_train.py`

**基于**: `configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py`

**关键修改**:
- 模型类型: `DualViewPose`
- 双backbone配置
- Dual pipeline配置
- 数据集: `BedlamDualViewDataset`

完整配置见本文档第3.3节。

---

### ⏳ 第五步：模型架构实现 (Day 3-5)

#### 5.1 创建VisionTransformerWithTaskTokens

**新建文件**: `mmpose/models/backbones/vit_with_task_tokens.py`

**基于**: `mmpose/models/backbones/vit.py`

**继承**: `VisionTransformer`

**关键修改**:
- 添加 `self.task_tokens` 参数 (nn.Parameter)
- 在forward中拼接task tokens
- 返回分离的 (image_tokens, task_tokens)

完整实现见本文档第3.2节。

**注册**: 修改 `mmpose/models/backbones/__init__.py`
```python
from .vit_with_task_tokens import VisionTransformerWithTaskTokens

__all__ = [
    # ... 原有
    'VisionTransformerWithTaskTokens',
]
```

#### 5.2 创建CrossViewFusion

**新建文件**: `mmpose/models/necks/cross_view_fusion.py`

**基于**: PyTorch `nn.TransformerEncoder`

**参数**: 
- embed_dim=768
- num_layers=3
- num_heads=12

完整实现见本文档第3.2节。

**注册**: 修改 `mmpose/models/necks/__init__.py`
```python
from .cross_view_fusion import CrossViewFusion

__all__ = [
    # ... 原有
    'CrossViewFusion',
]
```

#### 5.3 创建SMPLXRegressionHead

**新建文件**: `mmpose/models/heads/smplx_regression_head.py`

**基于**: `mmpose/models/heads/topdown_heatmap_simple_head.py` (MLP结构)

**功能**:
- Average pooling task tokens
- 2层MLP
- 输出SMPLX参数 (169维)
- get_loss() 方法

完整实现见本文档第3.2节。

**注册**: 修改 `mmpose/models/heads/__init__.py`
```python
from .smplx_regression_head import SMPLXRegressionHead

__all__ = [
    # ... 原有
    'SMPLXRegressionHead',
]
```

#### 5.4 创建DualViewPose检测器

**新建文件**: `mmpose/models/detectors/dual_view_pose.py`

**基于**: `mmpose/models/detectors/top_down.py`

**继承**: `BasePose`

**整合模块**:
- pov_backbone (UndistortViT)
- third_backbone (VisionTransformerWithTaskTokens)
- fusion_neck (CrossViewFusion)
- smplx_head (SMPLXRegressionHead)

完整实现见本文档第3.2节。

**注册**: 修改 `mmpose/models/detectors/__init__.py`
```python
from .dual_view_pose import DualViewPose

__all__ = [
    # ... 原有
    'DualViewPose',
]
```

---

### ⏳ 第六步：训练与调试 (Day 5-7)

#### 6.1 单元测试
```bash
# 测试pipeline
python tests/test_datasets/test_bedlam_dual_pipeline.py

# 测试模型前向传播
python tests/test_models/test_dual_view_pose.py
```

#### 6.2 首次训练
```bash
# 单GPU训练
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py

# 多GPU训练
bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4
```

#### 6.3 调试检查清单
- [ ] 数据加载正常 (双图shape正确)
- [ ] Pipeline输出正确 (pov_img, third_img都是Tensor)
- [ ] 模型前向不报错
- [ ] Loss值合理 (不是NaN)
- [ ] GPU内存足够
- [ ] 训练速度可接受

#### 6.4 可能的问题和解决
1. **OOM**: 减小batch_size或图片尺寸
2. **Loss爆炸**: 检查学习率，添加梯度裁剪
3. **Loss不下降**: 检查SMPLX参数范围，调整loss权重
4. **前向报错**: 检查tensor维度匹配

---

## 6. 关键问题与决策

### Q1: 3rd视角是否需要鱼眼畸变矫正?
**答**: 根据BEDLAM数据集，3rd视角可能也是鱼眼相机渲染的。需要检查3rd图片是否有畸变。

**决策**: 
- 如果有畸变 → 使用相同的`UndistortViT`
- 如果无畸变 → 使用标准`VisionTransformer`

### Q2: SMPLer-X backbone如何集成?
**答**: SMPLer-X使用task tokens来提取pose信息。

**决策**: 
- 阶段1: 用标准ViT替代，暂不使用task tokens
- 阶段2: 集成SMPLer-X完整实现

### Q3: Ground truth使用哪种格式?
**答**: 可以使用：
- 15个Mo2Cap2关节 (身体)
- 127个SMPLX关节 (全身)
- SMPLX参数 (body_pose, betas等)

**决策**: 初期使用15个Mo2Cap2关节，后期扩展到SMPLX参数

### Q4: 数据增强策略?
**答**: 双视角需要保持一致性的增强。

**决策**: 
- 几何增强: 两图使用相同参数 (rotation, flip等)
- 颜色增强: 两图可以独立 (brightness, contrast等)

---

## 7. 预期输出

### 数据集
```
data/bedlam_dual/
├── images_pov/          → 软链接到POV图片
├── images_3rd/          → 软链接到3rd图片
└── annotations/
    ├── train.pkl        (25,032 pairs)
    ├── val.pkl          (3,129 pairs)
    └── test.pkl         (3,130 pairs)
```

### PKL格式
```python
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            'mo2cap2_local_joints': (15, 3),
            'renderpeople_local_joints': (55, 3),
            'smplx_params': {
                'body_pose': (63,),
                'betas': (10,),
                'global_orient': (3,),
                'transl': (3,),
                'left_hand_pose': (45,),
                'right_hand_pose': (45,),
            }
        },
        # ... 31,291 pairs
    ]
}
```

---

## 8. 设计决策（已确认）

### 决策1：鱼眼畸变处理 ✅
**问题**：两个视角是否都需要鱼眼畸变矫正？

**决策**：**两个视角都使用鱼眼畸变处理**
- POV视角：使用 `UndistortViT` + 鱼眼畸变矫正
- 3rd视角：同样使用 `UndistortViT` + 鱼眼畸变矫正
- **原因**：BEDLAM数据集的两个视角都是用鱼眼相机渲染的，具有相同的畸变特性

### 决策2：Ground Truth类型 ✅
**问题**：训练目标是什么？

**决策**：**直接预测SMPLX参数（端到端）**
- **不进行** 3D关节位置转换
- **直接保留** SMPLX参数作为GT：
  - `body_pose`: (63,) - 身体姿态
  - `betas`: (10,) - 身体形状
  - `global_orient`: (3,) - 全局旋转
  - `transl`: (3,) - 全局平移
  - `left_hand_pose`: (45,) - 左手姿态
  - `right_hand_pose`: (45,) - 右手姿态
- **优势**：端到端学习，避免中间表示转换的误差

### 决策3：模型架构（Task Token方式）✅

**架构细节**：
```
1. Egocentric Stream:
   - Input: POV fisheye image (1024×1024)
   - Process: UndistortViT (鱼眼畸变矫正 + ViT编码)
   - Output: T'_ego (ego image tokens)

2. Third-Person Stream:
   - Input: 3rd fisheye image (1024×1024)
   - Process: UndistortViT (鱼眼畸变矫正 + ViT编码) + Task Tokens
   - Output: T'_3rd (3rd image tokens) + T'_task (task tokens)

3. Cross-View Fusion:
   - Input: [T'_ego, T'_3rd, T'_task] (concatenated)
   - Process: 3-layer Transformer
   - Output: T''_task (fused task tokens)

4. SMPLX Regression:
   - Input: T''_task
   - Process: MLP head
   - Output: SMPLX parameters (229维)
     - body_pose (63) + betas (10) + global_orient (3) + 
       transl (3) + left_hand (45) + right_hand (45) + 其他 (60)
```

**Task Tokens说明**：
- 参考SMPLer-X的设计
- Task tokens作为可学习的查询向量
- 通过注意力机制从图像tokens中提取姿态信息
- 3rd视角的ViT中添加task tokens，ego视角简单输出image tokens

### 决策4：数据配对 ✅
**确认**：**两个视角完全同步**
- 每一帧都有对应的POV和3rd图片
- 共享相同的SMPLX参数（Ground Truth）
- 31,291个完美配对的图像对

---

## 9. 更新后的数据格式

基于上述决策，PKL格式为：

```python
{
    'data_list': [
        {
            # 双视角图片路径
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            
            # SMPLX参数（Ground Truth - 训练目标）
            'smplx_params': {
                'body_pose': np.array(63,),      # 身体姿态
                'betas': np.array(10,),          # 身体形状
                'global_orient': np.array(3,),   # 全局旋转
                'transl': np.array(3,),          # 全局平移
                'left_hand_pose': np.array(45,), # 左手姿态
                'right_hand_pose': np.array(45,),# 右手姿态
            },
            
            # 可选字段（用于评估，非训练目标）
            'mo2cap2_local_joints': np.array(15, 3),      # 用于MPJPE评估
            'renderpeople_local_joints': np.array(55, 3), # 用于全身评估
        },
        # ... 31,291 pairs
    ]
}
```

**与单视角版本的区别**：
- ✅ 增加了3rd视角图片路径
- ✅ SMPLX参数作为主要训练目标（而非3D关节）
- ✅ 3D关节保留用于评估指标计算

---

## 10. 更新后的训练流程

```
数据加载
    ↓
Dataset返回: {pov_img, 3rd_img, smplx_params_gt}
    ↓
Pipeline处理
    ├─ POV图: 鱼眼畸变矫正 → Resize(256,256) → Normalize
    └─ 3rd图: 鱼眼畸变矫正 → Resize(256,256) → Normalize
    ↓
模型前向
    ├─ Ego Stream: UndistortViT(pov_img) → T'_ego [B, 256, 768]
    ├─ 3rd Stream: UndistortViT(3rd_img) + TaskTokens → T'_3rd [B, 256, 768], T'_task [B, N_task, 768]
    └─ Fusion: Transformer([T'_ego, T'_3rd, T'_task]) → T''_task [B, N_task, 768]
    ↓
Regression: MLP(T''_task) → pred_smplx_params [B, 229]
    ↓
Loss计算
    ├─ body_pose_loss: MSE(pred[:,:63], gt[:,:63])
    ├─ betas_loss: MSE(pred[:,63:73], gt[:,63:73])
    ├─ global_orient_loss: MSE(pred[:,73:76], gt[:,73:76])
    ├─ transl_loss: MSE(pred[:,76:79], gt[:,76:79])
    ├─ hand_pose_loss: MSE(pred[:,79:], gt[:,79:])
    └─ total_loss = Σ weighted_losses
    ↓
反向传播 + 优化
```

---

## 11. 参考文档

- `BEDLAM_EGO_DATASET_ADDED_AND_TRAINED_RECORD.md` - Ego数据集实现经验
- `BEDLAM_3RD_PERSON_REORGANIZATION.md` - 3rd图片重组记录
- `README_BEDLAM_PREPROCESSING.md` - 预处理说明
- `README.md` - 项目总体说明和dual-view架构描述

---

---

## 12. 代码复用总结

### 12.1 完全复用（无需修改）

| 模块 | 文件 | 用途 |
|-----|------|------|
| POV Backbone | `mmpose/models/egocentric/undistort_vit.py` | 鱼眼畸变矫正+ViT |
| 鱼眼矫正 | `mmpose/models/undistort_transformer/undistort_patch.py` | 几何变换 |
| 相机参数 | `mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json` | 鱼眼标定 |
| SMPLX模型 | `human_models/smplx/` | SMPLX前向传播 |
| 评估函数 | `mmpose/core/evaluation/pose3d_eval.py` | MPJPE计算 |

### 12.2 继承扩展（添加功能）

| 新类 | 基类 | 主要修改 |
|-----|------|---------|
| `VisionTransformerWithTaskTokens` | `VisionTransformer` | +task_tokens参数, 修改forward返回 |
| `DualViewPose` | `BasePose` | 整合4个模块，实现双图前向 |
| `SMPLXRegressionHead` | `nn.Module` | 参考topdown_heatmap_simple_head的MLP结构 |

### 12.3 新建模块（基于已有组件）

| 新模块 | 基于 | 复杂度 |
|-------|------|-------|
| `CrossViewFusion` | `nn.TransformerEncoder` | 低（3层标准Transformer） |
| 8个Dual Transforms | 对应的单图transforms | 低（主要是遍历双图） |
| `bedlam_dual_view_train.py` | `undistort_vit_heatmap_3d.py` | 低（配置修改） |

### 12.4 代码量估计

| 阶段 | 新增代码行数 | 修改代码行数 | 总工作量 |
|-----|------------|------------|---------|
| Pipeline扩展 | ~600 | ~20 (注册) | 中等 |
| 模型实现 | ~800 | ~40 (注册) | 中等 |
| 配置文件 | ~200 | 0 | 低 |
| **总计** | **~1600** | **~60** | **中等** |

---

## 13. 快速参考

### 13.1 关键设计决策

1. **两视角都是鱼眼**: POV用UndistortViT，3rd用标准ViT+TaskTokens
2. **训练目标**: SMPLX参数（169维），不是3D关节
3. **融合方式**: Task Token方式，3层Transformer
4. **数据格式**: `{'img': {'pov': ..., 'third': ...}}`

### 13.2 核心文件清单

**必须创建**:
1. `mmpose/models/backbones/vit_with_task_tokens.py`
2. `mmpose/models/necks/cross_view_fusion.py`
3. `mmpose/models/heads/smplx_regression_head.py`
4. `mmpose/models/detectors/dual_view_pose.py`
5. `configs/egofullbody/bedlam_dual_view_train.py`
6. 8个dual transforms in `mmpose/datasets/pipelines/ego_transform.py`

**必须修改**:
7. `mmpose/models/backbones/__init__.py`
8. `mmpose/models/necks/__init__.py`
9. `mmpose/models/heads/__init__.py`
10. `mmpose/models/detectors/__init__.py`
11. `mmpose/datasets/pipelines/__init__.py`

### 13.3 训练命令

```bash
# 1. 测试pipeline
python tests/test_datasets/test_bedlam_dual_pipeline.py

# 2. 测试模型
python tests/test_models/test_dual_view_pose.py

# 3. 单GPU训练
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py

# 4. 多GPU训练
bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4

# 5. 恢复训练
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
    --resume-from work_dirs/bedlam_dual_view/latest.pth
```

---

**Last Updated**: 2025-10-18 16:00  
**Status**: 架构设计完成，数据集构建完成 ✅  
**Current Task**: Pipeline扩展实现（8个dual transforms）  
**Next Milestone**: 模型架构实现  
**进度**: 30% (数据部分完成，模型部分待开始)

