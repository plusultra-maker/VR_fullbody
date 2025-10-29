# BEDLAM Dual View 实验记录

## 实验信息

**实验名称**: BEDLAM Dual View Training  
**当前运行时间**: 待启动  
**训练节点**: taku-g1  
**GPU**: 待定  
**Tmux Session**: `bedlam_dual_train`  

---

## 配置概览

### 数据集
- **名称**: BEDLAM Dual-View Dataset
- **训练集**: 待定 frames (train.pkl)
- **验证集**: 待定 frames (val.pkl)
- **测试集**: 待定 frames (test.pkl)
- **POV图像尺寸**: 1024×1024 (正方形鱼眼图像)
- **3rd图像尺寸**: 1280×720 → resize to 256×256
- **关节类型**: Mo2Cap2 (15 body joints)

### 模型架构

#### POV Stream (Egocentric View)
- **Backbone**: UndistortViT (ViT-Base)
  - Embedding dim: 768
  - Depth: 12 layers
  - Heads: 12
  - **Pretrained**: `vitpose_base_coco_aic_mpii.pth` ✅
  - **Undistortion**: UndistortPatch (fisheye → sphere mapping)
  - **Activation Checkpointing**: Disabled (`use_checkpoint=False`)

#### 3rd Stream (Third-Person View)
- **Backbone**: VisionTransformerWithTaskTokens (ViT-Base)
  - Embedding dim: 768
  - Depth: 12 layers
  - Heads: 12
  - **Task Tokens**: 19 tokens (1 shape + 18 body_pose)
  - **Pretrained**: `vitpose_base_coco_aic_mpii.pth` ✅
  - **No Undistortion**: Standard ViT (normal camera)

#### Fusion Module
- **Type**: CrossViewFusion (Transformer Encoder)
  - Layers: 3
  - Embed dim: 768
  - Heads: 12
  - Dropout: 0.1
  - **Parameters**: ~21M

#### SMPLX Head
- **Type**: BodyRotationNet (MLP Regression)
  - Input: Task tokens (768-dim)
  - Hidden: 512-dim
  - Output: SMPLX parameters
    - Body pose: 63-dim (21 joints × 3)
    - Global orient: 3-dim
    - Shape (beta): 10-dim
  - **3D Joint Loss**: ✅ Enabled
    - SMPLX Forward Kinematics
    - Mo2Cap2 15 joints extraction
    - MPJPE loss weight: 10.0
  - **Parameters**: ~1M

**Total Parameters**: ~194M

### Dual View要求（来自TODO_list.md 2025-10-20）

✅ **POV Stream**:
- 使用 UndistortViT（鱼眼undistortion）
- 不进行 CropCircle（图像已是正方形）
- ViT预训练权重：vitpose_base_coco_aic_mpii.pth
- 与 baseline 保持一致的 undistortion 设置

✅ **3rd Stream**:
- 标准 ViT backbone（不进行 undistortion）
- 添加 task tokens（body pose 18个 + shape 1个）
- ViT预训练权重：vitpose_base_coco_aic_mpii.pth
- 参数与 POV backbone 完全独立

✅ **Fusion**:
- Concat POV tokens + 3rd tokens (包括 task tokens)
- 3-6层 Transformer encoder
- 特征维度 d=768（匹配 ViT-Base）
- 注意力头数：12

✅ **Loss**:
- 不使用 2D loss（鱼眼模型不确定）
- SMPLX 参数 loss (body_pose, global_orient, betas)
- 3D joint MPJPE loss（从 SMPLX 参数计算）

✅ **Evaluation**:
- 主要指标：3D joint MPJPE
- 次要指标：PA-MPJPE
- 与 baseline 进行对比

### 训练配置
```python
# 关键参数
samples_per_gpu = 1          # Batch size per GPU
workers_per_gpu = 2          # DataLoader workers
total_epochs = 60
optimizer = Adam(lr=1e-4)
lr_scheduler = StepLR(warmup=500, step=[30, 50])

# 损失函数
loss = dict(
    body_pose_loss='L1Loss',
    global_orient_loss='L1Loss',
    betas_loss='L1Loss',
    joints_3d_loss='MPJPELoss',  # 3D joint loss
    loss_weights=dict(
        body_pose=1.0,
        global_orient=1.0,
        betas=0.1,
        joints_3d_mpjpe=10.0  # 重要！
    )
)

# 评估指标
metrics = ['mpjpe', 'pa-mpjpe']
save_best = 'mpjpe' (lower is better)

# 日志记录配置
log_config = dict(
    interval=50,  # 每50个iteration记录一次训练loss
    hooks=[
        dict(type='TextLoggerHook'),        # 文本日志
        dict(type='TensorboardLoggerHook')  # TensorBoard可视化 ✅
    ]
)

# Checkpoint保存配置
checkpoint_config = dict(interval=1)  # 每1个epoch保存一次checkpoint

# 验证配置
evaluation = dict(
    interval=1,  # 每1个epoch在验证集上评估一次
    metric=['mpjpe', 'pa-mpjpe'],  # 评估指标
    save_best='mpjpe',  # 保存MPJPE最低的模型
    rule='less'  # MPJPE越小越好
)
```

---

## 训练记录详解

### 📊 快速总结表

| 记录类型 | 频率 | 记录位置 | 包含内容 |
|---------|------|---------|---------|
| **训练Loss** | 每50 iterations | 文本日志 + TensorBoard | loss, mpjpe, lr, time |
| **验证集评估** | 每1 epoch | 文本日志 + TensorBoard | mpjpe, pa-mpjpe |
| **Model保存** | 每1 epoch | `work_dirs/bedlam_dual_view_train/` | `epoch_X.pth`, `latest.pth` |
| **最佳Model** | 每当MPJPE更低时 | `work_dirs/bedlam_dual_view_train/` | `best_mpjpe_epoch_X.pth` |

### 训练阶段记录内容

**每50个iteration记录：**
- `train/loss_body_pose` - Body pose参数损失
- `train/loss_global_orient` - Global orient参数损失
- `train/loss_betas` - Shape参数损失
- `train/loss_joints_3d_mpjpe` - 3D joint MPJPE损失 ⭐
- `train/loss_total` - 总损失（加权和）
- `train/lr` - 当前学习率
- `train/time` - 每个iteration的时间
- `train/data_time` - 数据加载时间

**每1个epoch评估：**
- `val/mpjpe` - 验证集MPJPE (mm) ⭐
- `val/pa-mpjpe` - 验证集PA-MPJPE (mm) ⭐

---

## 与Baseline对比

### 架构差异

| 组件 | Baseline | Dual View |
|-----|----------|-----------|
| **输入** | 单视角（POV only） | 双视角（POV + 3rd） |
| **Backbone** | 1× UndistortViT | 2× ViT (POV undistort + 3rd standard) |
| **Task Tokens** | ❌ 无 | ✅ 19个 (1 shape + 18 body) |
| **Fusion** | ❌ 无 | ✅ 3-layer Transformer |
| **Head** | Heatmap3DNet (3D heatmap) | BodyRotationNet (SMPLX regression) |
| **输出** | 3D joints (15×3) | SMPLX params → 3D joints |
| **参数量** | ~86M | ~194M |

### 训练差异

| 配置项 | Baseline | Dual View |
|--------|---------|-----------|
| Total epochs | 10 | 60 |
| Batch size | 1 | 1 |
| Learning rate | 1e-4 | 1e-4 |
| LR decay | Step [8,9] | Step [30,50] |
| Loss | MPJPELoss (3D only) | SMPLX param loss + MPJPE |
| Checkpoint freq | 每1 epoch | 每1 epoch |
| Eval freq | 每1 epoch | 每1 epoch |

### 预期性能对比

**Baseline预期（10 epochs）:**
- Final MPJPE: <100mm

**Dual View预期（60 epochs）:**
- Epoch 10: 与 baseline 相当（~100-120mm）
- Epoch 30: 显著提升（~80-100mm）
- Epoch 60: 最佳性能（<80mm）

**优势来源:**
1. **双视角融合**: 第三视角提供全局姿态信息，减少POV遮挡问题
2. **SMPLX参数化**: 更强的姿态先验，物理一致性更好
3. **Task tokens**: 显式建模不同参数类型（body pose vs shape）

---

## 预期结果

### 训练时长
- **每个iteration**: ~0.08s (estimated, 双backbone + fusion)
- **每个epoch**: 待定 samples × 0.08s ≈ 待定
- **总训练时长**: 60 epochs × 待定 ≈ **待定**

### 性能预期
基于ViT预训练权重、双视角融合、SMPLX先验：
- **Epoch 10**: MPJPE ~100-120mm (与baseline相当)
- **Epoch 30**: MPJPE ~80-100mm (开始超越baseline)
- **Epoch 60**: MPJPE <80mm (预期最佳)

---

## 查看训练状态

### 1. Attach到Tmux Session
```bash
tmux attach -t bedlam_dual_train
# Detach: Ctrl+B 然后按 D
```

### 2. 查看训练日志（不attach）
```bash
# 实时查看最后30行
tmux capture-pane -t bedlam_dual_train -p | tail -30

# 持续监控（每5秒刷新）
watch -n 5 'tmux capture-pane -t bedlam_dual_train -p | tail -30'
```

### 3. 查看Checkpoint文件
```bash
ls -lht work_dirs/bedlam_dual_view_train/
# 每个epoch会保存一个checkpoint: epoch_1.pth, epoch_2.pth, ...
# 最佳模型: best_mpjpe_epoch_*.pth
```

### 4. 查看训练日志文件
```bash
# 完整日志
cat work_dirs/bedlam_dual_view_train/*.log

# 实时跟踪
tail -f work_dirs/bedlam_dual_view_train/*.log
```

---

## TensorBoard可视化

### 启动TensorBoard
```bash
# 在新terminal中运行
conda activate VR_egowholemocap
tensorboard --logdir work_dirs/bedlam_dual_view_train --port 6007 --bind_all

# 或指定本地host
tensorboard --logdir work_dirs/bedlam_dual_view_train --port 6007
```

### 访问TensorBoard
```bash
# 本地访问
http://localhost:6007

# 远程访问（需要端口转发）
# 在本地机器执行:
ssh -L 6007:localhost:6007 boyang_intern@taku-g1

# 然后浏览器访问 http://localhost:6007
```

### TensorBoard可查看内容

**SCALARS - 训练指标** (每50 iterations更新):
- `train/loss_body_pose` - Body pose损失曲线
- `train/loss_global_orient` - Global orient损失曲线
- `train/loss_betas` - Shape损失曲线
- `train/loss_joints_3d_mpjpe` - 3D joint MPJPE损失曲线 ⭐
- `train/loss_total` - 总损失曲线
- `train/lr` - 学习率变化曲线
- `train/time` - 训练速度
- `train/data_time` - 数据加载时间

**SCALARS - 验证指标** (每1 epoch更新):
- `val/mpjpe` - 验证集MPJPE曲线 ⭐ **最重要**
- `val/pa-mpjpe` - 验证集PA-MPJPE曲线 ⭐ **最重要**

---

## 训练中断与恢复

### 检查训练是否在运行
```bash
# 检查tmux session
tmux list-sessions

# 检查GPU进程
nvidia-smi | grep python
```

### 如果训练意外中断，从checkpoint恢复
```bash
# 修改配置文件，添加resume_from
# configs/egofullbody/bedlam_dual_view_train.py
resume_from = 'work_dirs/bedlam_dual_view_train/latest.pth'

# 重新启动训练
bash scripts/run_bedlam_dual_training.sh 5 bedlam_dual_resume
```

---

## 评估最佳模型

训练完成后，评估最佳checkpoint：

```bash
# 找到最佳模型
BEST_MODEL=$(ls work_dirs/bedlam_dual_view_train/best_mpjpe_epoch_*.pth | head -1)
echo "Best model: $BEST_MODEL"

# 在验证集上评估
CUDA_VISIBLE_DEVICES=5 python tools/test.py \
    configs/egofullbody/bedlam_dual_view_train.py \
    $BEST_MODEL \
    --eval mpjpe pa-mpjpe \
    --work-dir work_dirs/bedlam_dual_view_eval

# 在测试集上评估
CUDA_VISIBLE_DEVICES=5 python tools/test.py \
    configs/egofullbody/bedlam_dual_view_train.py \
    $BEST_MODEL \
    --eval mpjpe pa-mpjpe \
    --cfg-options data.test.ann_file=data/bedlam_dual/annotations/test.pkl
```

---

## 与Baseline性能对比

训练完成后，进行详细对比分析：

### 1. 收集指标

```bash
# Baseline最佳MPJPE
BASELINE_MPJPE=$(grep "best_mpjpe" work_dirs/bedlam_baseline/*.log | tail -1)

# Dual View最佳MPJPE
DUAL_MPJPE=$(grep "best_mpjpe" work_dirs/bedlam_dual_view_train/*.log | tail -1)

echo "Baseline MPJPE: $BASELINE_MPJPE"
echo "Dual View MPJPE: $DUAL_MPJPE"
```

### 2. 对比维度

| 维度 | Baseline | Dual View | 提升 |
|-----|----------|-----------|------|
| **MPJPE** | 待测 | 待测 | 待计算 |
| **PA-MPJPE** | 待测 | 待测 | 待计算 |
| **训练时间** | ~3小时 (10 epochs) | 待测 (60 epochs) | - |
| **参数量** | ~86M | ~194M | +125% |
| **推理速度** | 待测 | 待测 | 待测 |

### 3. 分析重点

- ✅ **绝对性能**: Dual view是否显著降低MPJPE？
- ✅ **收敛速度**: Epoch 10时是否已经接近baseline？
- ✅ **长期收敛**: 60 epochs后是否有持续提升？
- ✅ **参数效率**: 2倍参数量是否带来相应的性能提升？

---

## 文件输出

### Checkpoint文件
- `work_dirs/bedlam_dual_view_train/epoch_*.pth` - 每个epoch的checkpoint
- `work_dirs/bedlam_dual_view_train/best_mpjpe_epoch_*.pth` - 最佳模型
- `work_dirs/bedlam_dual_view_train/latest.pth` - 最新checkpoint（用于恢复）

### 日志文件
- `work_dirs/bedlam_dual_view_train/*.log` - 训练日志
- `work_dirs/bedlam_dual_view_train/events.out.tfevents.*` - TensorBoard日志

### 配置备份
- `work_dirs/bedlam_dual_view_train/*.py` - 训练时使用的配置文件备份

---

## 下一步计划

训练完成后：
1. ✅ 评估最佳模型在验证集/测试集上的MPJPE和PA-MPJPE
2. ✅ 与Baseline进行详细对比分析
3. ✅ 分析不同loss component的贡献
4. 🔄 如果性能良好，考虑：
   - 添加hand tokens和hand pose head（版本2）
   - 增加训练epochs（80-100）
   - 尝试更大的batch size（如果GPU允许）
   - 引入数据增强策略
5. 🔄 编写论文/报告，总结双视角融合效果

---

## 备注

- **配置文件**: `configs/egofullbody/bedlam_dual_view_train.py`
- **文档参考**: 
  - `BEDLAM_DUAL_VIEW_IMPLEMENTATION_DETAILS.md` (实现细节)
  - `DUAL_VIEW_IMPLEMENTATION_SUMMARY.md` (架构总结)
  - `TODO_list.md` (需求文档)
- **代码修改**: 
  - `mmpose/utils/smplx_utils.py` (SMPLX Forward Kinematics)
  - `mmpose/models/heads/body_rotation_net.py` (3D joint loss集成)
- **环境**: VR_egowholemocap (conda), MMCV 1.7.1, MMPose 0.29.0

---

**实验负责人**: boyang_intern  
**记录日期**: 2025-10-21  
**状态**: 🟡 准备启动
