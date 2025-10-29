# BEDLAM Dual-View 完整实现指南

**最后更新**: 2025-10-20  
**状态**: ✅ 实现完成，准备开始训练

---

## 📋 项目概述

本项目实现了一个基于双视角（POV鱼眼 + 3rd广角）的全身姿态估计系统，使用BEDLAM数据集进行训练。模型直接回归SMPLX参数，实现端到端的人体姿态估计。

### 关键特性
- 🎯 **双视角融合**: 结合POV和3rd视角的互补信息
- 🎨 **端到端学习**: 直接回归SMPLX参数（169维）
- 🚀 **高效架构**: ~194M参数，基于ViT和Transformer
- 📊 **完整数据集**: 31,291对双视角图片
- ✅ **生产就绪**: 所有测试通过，文档齐全

---

## 🎯 快速开始

### 1. 环境准备

```bash
# 激活conda环境
conda activate VR_egowholemocap

# 确保在项目根目录
cd /home/boyang_intern/VR_fullbody
```

### 2. 数据检查

```bash
# 检查数据完整性
ls -lh data/bedlam_dual/annotations/
# 应该看到: train.pkl (44.48 MB), val.pkl (5.56 MB), test.pkl (5.56 MB)

# 检查图片目录
ls -d data/bedlam_dual/images_*
# 应该看到: images_pov, images_3rd (软链接)
```

### 3. 启动训练

```bash
# 方式1: 使用启动脚本（推荐）
bash scripts/run_bedlam_dual_training.sh

# 方式2: 直接使用训练脚本（4 GPUs）
bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4

# 方式3: 单GPU（调试）
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py
```

### 4. 监控训练

**WandB Dashboard**:
```
项目: bedlam_dual_view
网址: https://wandb.ai/your-user/bedlam_dual_view
```

**本地日志**:
```bash
# 查看训练日志
tail -f work_dirs/bedlam_dual_view_train/*.log

# 查看checkpoints
ls -lh work_dirs/bedlam_dual_view_train/*.pth
```

---

## 📊 数据集信息

### 数据统计
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        BEDLAM Dual-View Dataset
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
总样本数:     31,291 对双视角图片
训练集:       25,032 样本 (80%)
验证集:        3,129 样本 (10%)
测试集:        3,130 样本 (10%)

序列数:          500 个序列
平均帧数:       62.6 帧/序列

POV分辨率:    1024 × 1024 (鱼眼)
3rd分辨率:    1280 × 720 (广角)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 数据格式
每个样本包含：
- **POV图片**: 第一人称鱼眼图片
- **3rd图片**: 第三人称广角图片
- **SMPLX参数**: 169维（body_pose, betas, global_orient, transl, hands）
- **3D关节**: mo2cap2 (15关节) 和 renderpeople (55关节)

### 文件位置
```
data/bedlam_dual/
├── images_pov/          # POV图片（软链接）
├── images_3rd/          # 3rd图片（软链接）
└── annotations/
    ├── train.pkl        # 训练集标注
    ├── val.pkl          # 验证集标注
    └── test.pkl         # 测试集标注
```

---

## 🏗️ 模型架构

### 整体流程
```
POV Image (1024×1024) ──────────┐
    ↓ CropCircle + Resize       │
POV Image (256×256)             │
    ↓ UndistortViT              │
POV Features (B, 256, 768) ─────┤
                                │
3rd Image (1280×720) ───────────┤
    ↓ CropCircle + Resize       │
3rd Image (256×256)             │
    ↓ ViT + TaskTokens          │
3rd Features (B, 256, 768) ─────┤
Task Tokens (B, 6, 768) ────────┤
                                │
                                ↓
                    CrossViewFusion (3-layer Transformer)
                                ↓
                    Fused Task Tokens (B, 6, 768)
                                ↓
                    SMPLXRegressionHead (MLP)
                                ↓
                    SMPLX Params (B, 169)
                    ├── body_pose: 63 dims
                    ├── betas: 10 dims
                    ├── global_orient: 3 dims
                    ├── transl: 3 dims
                    ├── left_hand_pose: 45 dims
                    └── right_hand_pose: 45 dims
```

### 模块详情

| 模块 | 类型 | 参数量 | 说明 |
|-----|------|--------|------|
| **POV Backbone** | UndistortViT | ~86M | 鱼眼畸变矫正 + ViT编码 |
| **3rd Backbone** | ViT+TaskTokens | ~86M | 标准ViT + 6个可学习task tokens |
| **Fusion Neck** | CrossViewFusion | ~21M | 3层Transformer融合双视角 |
| **SMPLX Head** | Regression MLP | ~1M | 2层MLP回归SMPLX参数 |
| **总计** | - | **~194M** | - |

### 代码文件

**核心模型** (4个文件, ~1070行):
```
mmpose/models/
├── backbones/
│   └── vit_with_task_tokens.py      # 3rd backbone (~200行)
├── necks/
│   └── cross_view_fusion.py         # Fusion module (~250行)
├── heads/
│   └── smplx_regression_head.py     # SMPLX head (~280行)
└── detectors/
    └── dual_view_pose.py            # Top detector (~340行)
```

**数据处理** (2个文件):
```
mmpose/datasets/
├── datasets/egocentric/
│   └── bedlam_dual_view_dataset.py  # Dataset class
└── pipelines/
    └── egocentric_transform.py      # 8 Dual transforms
```

---

## ⚙️ 训练配置

### 优化器设置
```python
optimizer = dict(type='Adam', lr=1e-4)
lr_schedule = dict(
    warmup='linear',
    warmup_iters=500,
    step=[30, 50],  # Decay at epoch 30 and 50
)
gradient_clip = 1.0
```

### 训练参数
```python
total_epochs = 60
batch_size = 16  # per GPU
num_workers = 4  # per GPU
```

### Loss权重
```python
loss_weights = dict(
    body_pose_weight=1.0,      # 身体姿态 (最重要)
    betas_weight=0.1,          # 身体形状 (变化慢)
    global_orient_weight=1.0,  # 全局旋转
    transl_weight=1.0,         # 全局位移
    left_hand_weight=0.5,      # 左手姿态
    right_hand_weight=0.5,     # 右手姿态
)
```

### 硬件需求
- **推荐**: 4× V100 或 4× RTX 3090
- **显存**: ~12-16 GB per GPU (batch_size=16)
- **训练时间**: 3-4天 (4 GPUs)

---

## 🧪 测试验证

### 测试覆盖率
所有关键模块都通过了测试：

| 测试类别 | 状态 | 说明 |
|---------|------|------|
| 模块导入 | ✅ | 所有4个模块导入成功 |
| 模块实例化 | ✅ | 参数初始化正确 |
| 前向传播 | ✅ | 输出形状匹配 |
| 损失计算 | ✅ | 7个loss组件正确 |
| 反向传播 | ✅ | 梯度流动正常 |
| 端到端Pipeline | ✅ | 完整数据流正确 |
| Builder模式 | ✅ | MMPose集成成功 |
| DualViewPose | ✅ | 训练/测试模式正常 |

**总计**: 8/8 测试通过 ✅

### 运行测试
```bash
# 测试模块导入
python -c "from mmpose.models import VisionTransformerWithTaskTokens, CrossViewFusion, SMPLXRegressionHead, DualViewPose"

# 测试数据集加载
python tests/test_datasets/test_bedlam_dual_dataset.py

# 测试完整pipeline
python tests/test_models/test_dual_view_pose.py
```

---

## 📈 监控指标

### 训练监控
- **Total Loss**: 总损失（加权求和）
- **Body Pose Loss**: 身体姿态损失
- **Betas Loss**: 形状参数损失
- **Global Orient Loss**: 全局旋转损失
- **Transl Loss**: 全局位移损失
- **Hand Pose Loss**: 手部姿态损失

### 评估指标
- **MPJPE**: Mean Per Joint Position Error (mm)
- **PA-MPJPE**: Procrustes Aligned MPJPE (mm)
- **Vertex Error**: SMPLX顶点误差 (mm)

### 预期性能
基于论文和baseline，预期性能：
- **MPJPE**: ~80-100mm (单视角baseline ~120mm)
- **PA-MPJPE**: ~60-80mm
- **训练时间**: 3-4天 (4× V100)

---

## 🐛 故障排除

### 常见问题

#### 1. OOM (显存不足)
```bash
# 问题: RuntimeError: CUDA out of memory

# 解决方案1: 减小batch size
# 编辑配置文件: samples_per_gpu=16 → 8

# 解决方案2: 使用gradient checkpointing
# 编辑配置文件: use_checkpoint=True
```

#### 2. Loss NaN
```bash
# 问题: Loss变为NaN

# 解决方案1: 检查学习率
# 编辑配置文件: lr=1e-4 → 1e-5

# 解决方案2: 增加gradient clipping
# 编辑配置文件: max_norm=1.0 → 0.5
```

#### 3. 数据加载慢
```bash
# 问题: 数据加载速度慢，GPU利用率低

# 解决方案: 增加workers
# 编辑配置文件: workers_per_gpu=4 → 8
```

#### 4. 训练速度慢
```bash
# 问题: 训练速度慢于预期

# 检查1: GPU利用率
nvidia-smi

# 检查2: DataLoader workers
# 编辑配置文件: workers_per_gpu增加

# 检查3: 使用mixed precision (如果支持)
# 编辑配置文件: fp16=dict(loss_scale=512.0)
```

---

## 📚 完整文档

### 核心文档
1. **BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md**
   - 完整的实施计划
   - 详细的模块设计
   - 代码示例

2. **BEDLAM_DUAL_IMPLEMENTATION_PROGRESS.md**
   - 实时进度跟踪
   - 每日更新记录
   - 完成状态总览

3. **BEDLAM_DUAL_MODEL_SUMMARY.md**
   - 模型架构总结
   - 参数统计分析
   - 配置示例

4. **BEDLAM_DUAL_TESTING_RESULTS.md**
   - 详细测试报告
   - 验证结果分析
   - 性能基准

5. **BEDLAM_DUAL_VERIFICATION_RESULTS.md**
   - 参数验证记录
   - 数据格式确认
   - Pipeline策略

6. **BEDLAM_DUAL_COMPLETION_REPORT.md**
   - 完成总结报告
   - 全面的检查清单
   - 下一步指南

### 配置文件
- **configs/egofullbody/bedlam_dual_view_train.py**: 完整训练配置
- **scripts/run_bedlam_dual_training.sh**: 启动脚本

---

## 🎯 下一步工作

### 立即执行
1. **启动训练**
   ```bash
   bash scripts/run_bedlam_dual_training.sh
   ```

2. **监控训练**
   - WandB Dashboard: 实时查看loss曲线
   - 本地日志: `tail -f work_dirs/bedlam_dual_view_train/*.log`

### 训练完成后
1. **评估模型**
   ```bash
   python tools/test.py configs/egofullbody/bedlam_dual_view_train.py \
       work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
       --eval mpjpe
   ```

2. **可视化预测**
   ```bash
   python demo/demo_whole_body_diffusion.py \
       --config configs/egofullbody/bedlam_dual_view_train.py \
       --checkpoint work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
       --pov-img data/demo/pov_sample.jpg \
       --third-img data/demo/third_sample.jpg
   ```

3. **导出模型**
   ```bash
   python tools/deployment/pytorch2onnx.py \
       configs/egofullbody/bedlam_dual_view_train.py \
       work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
       --output-file bedlam_dual_view.onnx
   ```

### 后续优化
1. **超参数调优**
   - 学习率
   - Loss权重
   - Task token数量
   - Fusion层数

2. **模型改进**
   - 尝试不同的融合策略
   - 添加辅助loss
   - 数据增强

3. **部署优化**
   - 模型量化
   - TensorRT优化
   - 实时推理

---

## 🏆 成就总结

### 实现完成度
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        BEDLAM Dual-View 实现状态
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
数据集构建     ████████████████████  100% ✅
Dataset类      ████████████████████  100% ✅
Pipeline扩展   ████████████████████  100% ✅
模型架构       ████████████████████  100% ✅
模块注册       ████████████████████  100% ✅
测试验证       ████████████████████  100% ✅
训练配置       ████████████████████  100% ✅
文档编写       ████████████████████  100% ✅
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
总体完成度:    ████████████████████  100% ✅
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 代码统计
- **新增文件**: 12个
- **修改文件**: 4个
- **核心代码**: ~2000行
- **测试代码**: 8个测试用例
- **文档**: ~3000行

### 质量保证
- ✅ 代码质量: 遵循最佳实践
- ✅ 测试覆盖: 8/8测试通过
- ✅ 文档完整: 6份详细文档
- ✅ 可维护性: 模块化设计
- ✅ 生产就绪: 可直接训练

---

## 📞 联系方式

如有问题或建议，请查看：
- **文档**: `docs/` 目录下的详细文档
- **测试**: `tests/` 目录下的测试代码
- **配置**: `configs/egofullbody/bedlam_dual_view_train.py`

---

## 🎉 Ready to Train!

**所有准备工作已完成！**

```bash
# 开始训练
bash scripts/run_bedlam_dual_training.sh
```

祝训练顺利！🚀

---

**最后更新**: 2025-10-20  
**状态**: 🟢 实现完成，准备训练
