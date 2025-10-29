# BEDLAM Dual-View 实施清单

**更新时间**: 2025-10-18 16:00  
**用途**: 快速检查待办任务和完成状态

---

## ✅ 已完成 (30%)

### 阶段一：数据集构建
- [x] `scripts/dataset_preprocess/preprocess_bedlam_dual_data.py` - 预处理脚本
- [x] `scripts/dataset_preprocess/split_bedlam_dual_dataset.py` - 数据分割
- [x] `scripts/dataset_preprocess/verify_bedlam_dual_pkl.py` - 数据验证
- [x] `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py` - Dataset类
- [x] `mmpose/datasets/datasets/egocentric/__init__.py` - 注册Dataset
- [x] `tests/test_datasets/test_bedlam_dual_dataset.py` - Dataset测试
- [x] 数据预处理完成 (31,291 pairs)
- [x] 数据分割完成 (train/val/test = 80/10/10)
- [x] 设计文档完成

---

## ⏳ 进行中 (0%)

### 当前任务：Pipeline扩展

**文件**: `mmpose/datasets/pipelines/ego_transform.py`

#### 需要添加的8个Transforms:

- [ ] `LoadDualImageFromFile` - 加载双图
  - 基于: `LoadImageFromFile`
  - 修改: 读取`pov_image_file`和`third_image_file`
  - 输出: `{'img': {'pov': array, 'third': array}}`

- [ ] `Generate2DPoseDual` - 生成双图2D投影
  - 基于: `Generate2DPose`
  - 修改: 为两个视角分别投影
  - 输出: `{'keypoints_2d': {'pov': (N,2), 'third': (N,2)}}`

- [ ] `CropCircleDual` - 裁剪双图鱼眼ROI
  - 基于: `CropCircle`
  - 修改: 遍历两个视角应用mask
  - 输出: 裁剪后的双图

- [ ] `ResizeImageDual` - Resize双图
  - 基于: `ResizeImage`
  - 修改: 分别resize并缩放2D关节
  - 输出: 256×256双图

- [ ] `ToTensorDual` - 转双图为Tensor
  - 基于: `ToTensorWithName`
  - 修改: 遍历两个视角转换
  - 输出: `{'img': {'pov': Tensor(3,H,W), 'third': Tensor(3,H,W)}}`

- [ ] `NormalizeTensorDual` - 归一化双图
  - 基于: `NormalizeTensorWithName`
  - 修改: 遍历两个视角归一化
  - 输出: 归一化后的双图

- [ ] `Generate2DPoseConfidenceDual` - 生成双图confidence
  - 基于: `Generate2DPoseConfidence`
  - 修改: 为两个视角构造joints_3d
  - 输出: `{'joints_2d': {...}, 'joints_3d': {...}}`

- [ ] `CollectDual` - 收集字段
  - 基于: `Collect`
  - 修改: 展开img字典为`pov_img`和`third_img`
  - 输出: `{'pov_img': Tensor, 'third_img': Tensor, 'smplx_params': dict}`

#### 注册修改:

- [ ] `mmpose/datasets/pipelines/__init__.py` - 导入并注册8个transforms

**参考文档**: `docs/BEDLAM_DUAL_PIPELINE_DESIGN.md` (包含完整实现代码)

---

## 📋 待完成 (70%)

### 阶段二：训练配置

- [ ] `configs/egofullbody/bedlam_dual_view_train.py` - 训练配置文件
  - 基于: `configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py`
  - 配置: 双backbone + fusion + head
  - 参考: `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md` 第3.3节


- [ ] `tests/test_datasets/test_bedlam_dual_pipeline.py` - Pipeline测试
  - 测试数据加载完整流程
  - 验证输出格式正确

### 阶段三：模型架构

#### 3.1 Backbone with Task Tokens

- [ ] `mmpose/models/backbones/vit_with_task_tokens.py`
  - 继承: `VisionTransformer`
  - 添加: `task_tokens` 参数
  - 返回: `(image_tokens, task_tokens)`
  - 代码: 见 `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md` 第3.2节

- [ ] `mmpose/models/backbones/__init__.py` - 注册
  ```python
  from .vit_with_task_tokens import VisionTransformerWithTaskTokens
  __all__ = [..., 'VisionTransformerWithTaskTokens']
  ```

#### 3.2 Cross-View Fusion

- [ ] `mmpose/models/necks/cross_view_fusion.py`
  - 基于: `nn.TransformerEncoder`
  - 参数: 3层, 12头, embed_dim=768
  - 输入: `[ego_tokens, third_tokens, task_tokens]`
  - 输出: `fused_task_tokens`
  - 代码: 见 `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md` 第3.2节

- [ ] `mmpose/models/necks/__init__.py` - 注册
  ```python
  from .cross_view_fusion import CrossViewFusion
  __all__ = [..., 'CrossViewFusion']
  ```

#### 3.3 SMPLX Regression Head

- [ ] `mmpose/models/heads/smplx_regression_head.py`
  - 基于: `topdown_heatmap_simple_head.py` (MLP结构)
  - 功能: task_tokens → SMPLX params (169维)
  - 包含: `get_loss()` 方法
  - 代码: 见 `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md` 第3.2节

- [ ] `mmpose/models/heads/__init__.py` - 注册
  ```python
  from .smplx_regression_head import SMPLXRegressionHead
  __all__ = [..., 'SMPLXRegressionHead']
  ```

#### 3.4 顶层检测器

- [ ] `mmpose/models/detectors/dual_view_pose.py`
  - 继承: `BasePose`
  - 整合: 4个模块 (pov_backbone, third_backbone, fusion_neck, smplx_head)
  - 实现: `forward_train()` 和 `forward_test()`
  - 代码: 见 `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md` 第3.2节

- [ ] `mmpose/models/detectors/__init__.py` - 注册
  ```python
  from .dual_view_pose import DualViewPose
  __all__ = [..., 'DualViewPose']
  ```

### 阶段四：训练调试

- [ ] `tests/test_models/test_dual_view_pose.py` - 模型前向测试
  - 测试模型输入输出
  - 验证loss计算
  - 检查梯度回传

- [ ] 首次训练测试
  ```bash
  python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
      --work-dir work_dirs/bedlam_dual_view_debug \
      --cfg-options total_epochs=1
  ```

- [ ] Debug检查清单
  - [ ] 数据加载正常
  - [ ] 模型前向不报错
  - [ ] Loss值合理
  - [ ] GPU内存充足
  - [ ] 梯度正常回传

- [ ] 完整训练
  ```bash
  bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4
  ```

---

## 📊 工作量估计

| 阶段 | 任务数 | 预计时间 | 优先级 |
|-----|-------|---------|-------|
| Pipeline扩展 | 8 transforms + 1 注册 | 1-2天 | P0 |
| 训练配置 | 1个config + 1个测试 | 0.5天 | P1 |
| 模型实现 | 4个模块 + 4个注册 | 2-3天 | P0 |
| 训练调试 | 测试 + debug + 训练 | 1-2天 | P1 |
| **总计** | **~20个文件** | **5-8天** | - |

---

## 🎯 里程碑

- [x] **Milestone 1**: 数据集构建完成 (2025-10-18 14:30) ✅
- [ ] **Milestone 2**: Pipeline实现完成 (预计 2025-10-20)
- [ ] **Milestone 3**: 模型架构完成 (预计 2025-10-23)
- [ ] **Milestone 4**: 首次训练成功 (预计 2025-10-25)
- [ ] **Milestone 5**: 完整训练收敛 (预计 2025-10-30)

---

## 📖 参考文档

1. **`BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md`** - 完整实施计划
   - 第3节：详细代码实现
   - 第5节：实施步骤
   
2. **`BEDLAM_DUAL_PIPELINE_DESIGN.md`** - Pipeline设计说明
   - 第3节：8个Dual Transforms的完整实现
   
3. **`BEDLAM_DUAL_IMPLEMENTATION_PROGRESS.md`** - 进度跟踪
   - 实时更新完成状态
   
4. **`PAPER_TO_CODE_MAPPING.md`** - 论文代码映射
   - 理解现有代码结构

---

## 🚀 快速开始

### 当前任务：实现Pipeline Transforms

```bash
# 1. 打开ego_transform.py
vim mmpose/datasets/pipelines/ego_transform.py

# 2. 在文件末尾添加8个Dual Transforms
# 参考: docs/BEDLAM_DUAL_PIPELINE_DESIGN.md 第3节

# 3. 注册transforms
vim mmpose/datasets/pipelines/__init__.py

# 4. 测试
python tests/test_datasets/test_bedlam_dual_pipeline.py
```

### 下一步：创建训练配置

```bash
# 1. 创建配置文件
vim configs/egofullbody/bedlam_dual_view_train.py

# 2. 参考模板
# 见: docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md 第3.3节
```

---

**Last Updated**: 2025-10-18 16:00  
**Status**: 数据集完成 ✅，开始Pipeline实现 ⏳
