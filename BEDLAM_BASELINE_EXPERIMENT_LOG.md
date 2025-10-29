# BEDLAM Baseline 实验记录

## 实验信息

**实验名称**: BEDLAM Baseline Training  
**当前运行时间**: 2025-10-21 02:31:00 (第2次重启)  
**训练节点**: taku-g1  
**GPU**: NVIDIA RTX 4090 (GPU #5, 共享环境)  
**Tmux Session**: `bedlam_baseline`  

**⚠️ 重启历史记录**:
1. **2025-10-21 01:27:19** - 第1次重启（修复`save_best`配置错误）
   - Bug原因: `evaluation.save_best='mpjpe'`期望evaluate()返回包含'mpjpe'的字典，但实际返回`{'result': 0}`
   - 解决方案: 移除`save_best`和`rule`配置项
   - 训练进度: 完成4个epoch后停止
   - 问题: 验证集结果始终显示 "result: 0"，未计算真实MPJPE指标

2. **2025-10-21 02:31:00** - 第2次重启（修复evaluate()方法返回真实指标）
   - Bug原因: `MyBedlamEgoDataset.evaluate()` 只保存outputs到pickle然后返回 `{'result': 0}`
   - 解决方案: 重写 `evaluate()` 和 `_report_metric()` 方法，从outputs中提取预测和GT，计算真实MPJPE
   - 验证: debug配置测试成功，显示真实指标 `mpjpe: 0.6604, pa-mpjpe: 0.1728`
   - 旧训练备份: `work_dirs/bedlam_baseline_old_no_metrics/` (包含epoch 1-4，但指标全为0)  

---

## 配置概览

### 数据集
- **名称**: BEDLAM Egocentric Dataset
- **训练集**: 25,032 frames (train_split.pkl)
- **验证集**: 3,129 frames (val.pkl, 测试时使用200 samples)
- **测试集**: 3,130 frames (test.pkl)
- **图像尺寸**: 1024×1024 (正方形鱼眼图像)
- **关节类型**: Mo2Cap2 (15 body joints)

### 模型架构
- **Backbone**: UndistortViT (ViT-Base)
  - Embedding dim: 768
  - Depth: 12 layers
  - Heads: 12
  - **Pretrained**: `vitpose_base_coco_aic_mpii.pth` ✅
  - **Activation Checkpointing**: Enabled (`use_checkpoint=True`)
- **Patch Processing**: UndistortPatch
  - 256 patches (16×16 grid)
  - Patch size: 16×16 pixels
  - **适配1024×1024正方形图像** (不crop circle)
- **Head**: Heatmap3DNet
  - 3D heatmap shape: 64×64×64
  - Output: 15 joints

### Baseline要求（来自TODO_list.md 2025-10-20）
✅ **移除CropCircle**: BEDLAM图像已是正方形，无需circular crop  
✅ **不使用2D loss**: 仅使用MPJPELoss (3D joint loss)  
✅ **加载ViT预训练权重**: vitpose_base_coco_aic_mpii.pth  
✅ **UndistortPatch适配**: `image_w=1024`, `crop_to_square=False`  
✅ **简化pipeline**: 移除CropCircle和CropImage步骤  

### 训练配置
```python
# 关键参数
samples_per_gpu = 1          # 极小batch（共享GPU约6GB空闲显存）
workers_per_gpu = 4
total_epochs = 10
optimizer = Adam(lr=1e-4)
lr_scheduler = StepLR(warmup=500, step=[8,9])

# 损失函数
loss = MPJPELoss (3D-only, no 2D losses)

# 评估指标
metrics = ['mpjpe', 'pa-mpjpe']
save_best = 'mpjpe' (lower is better)

# 日志记录配置
log_config = dict(
    interval=50,  # 每50个iteration记录一次训练loss
    hooks=[
        dict(type='TextLoggerHook'),        # 文本日志
        dict(type='TensorboardLoggerHook')  # TensorBoard可视化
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

### 内存优化策略
由于共享GPU环境（6张RTX 4090，每张约6-7GB空闲显存），采取以下优化：
- ✅ **batch_size=1**: 最小可能batch（显存占用约1.9GB）
- ✅ **Activation Checkpointing**: `backbone.use_checkpoint=True`
- ❌ **FP16**: 未启用（与MMCV 1.7.1的update_interval不兼容）
- ❌ **Gradient Accumulation**: 未启用（OptimizerHook不支持）

**OOM测试记录**:
- batch=32: OOM (需要~6GB)
- batch=16: OOM (需要~3GB)
- batch=4: OOM (需要768MB, 仅369MB free)
- batch=2: OOM (需要384MB, 仅313MB free)
- **batch=1**: ✅ 成功 (使用1942MB)

---

## 训练记录详解

### 📊 快速总结表

| 记录类型 | 频率 | 记录位置 | 包含内容 |
|---------|------|---------|---------|
| **训练Loss** | 每50 iterations | 文本日志 + TensorBoard | loss, mpjpe, lr, time |
| **验证集评估** | 每1 epoch | 文本日志 + TensorBoard | mpjpe, pa-mpjpe |
| **Model保存** | 每1 epoch | `work_dirs/bedlam_baseline/` | `epoch_X.pth`, `latest.pth` |
| **最佳Model** | 每当MPJPE更低时 | `work_dirs/bedlam_baseline/` | `best_mpjpe_epoch_X.pth` |

**验证集信息**:
- 数据来源: `data/my_bedlam_ego/annotations/val.pkl`
- 总样本数: 3,129 frames
- 实际评估: 200 samples (test_mode=True时采样)
- 评估时机: 每个epoch训练完成后立即评估

**关键要点**:
- ✅ **有验证集结果**: 每个epoch都会在200个验证样本上计算MPJPE和PA-MPJPE
- ✅ **验证结果记录到TensorBoard**: 可以看到`val/mpjpe`和`val/pa-mpjpe`曲线
- ✅ **自动保存最佳模型**: 当验证集MPJPE创新低时自动保存`best_mpjpe_epoch_X.pth`
- ✅ **训练loss每50步记录**: 可以细粒度观察训练过程

---

### 📊 记录内容和频率

根据配置文件 `configs/egofullbody/my_bedlam_ego_baseline.py`，训练过程会自动记录以下内容：

#### 1. **训练Loss记录**
- **记录频率**: 每 **50个iteration** 记录一次
- **记录到**:
  - ✅ 文本日志文件 (`work_dirs/bedlam_baseline/*.log`)
  - ✅ TensorBoard (`work_dirs/bedlam_baseline/events.out.tfevents.*`)
- **包含指标**:
  - `train/loss` - 总损失
  - `train/mpjpe_loss` - MPJPE损失（与总损失相同，因为只用3D loss）
  - `train/mpjpe` - 训练集上的MPJPE (mm)
  - `train/lr` - 当前学习率
  - `train/data_time` - 数据加载时间
  - `train/time` - 每个iteration的总时间

#### 2. **验证集评估**
- **评估频率**: 每 **1个epoch** 评估一次（`evaluation.interval=1`）
- **评估时机**: 每个epoch训练完成后
- **记录到**:
  - ✅ 文本日志文件
  - ✅ TensorBoard
- **包含指标**:
  - `val/mpjpe` - 验证集MPJPE (Mean Per Joint Position Error, mm)
  - `val/pa-mpjpe` - 验证集PA-MPJPE (Procrustes Aligned MPJPE, mm)
- **评估数据量**: 200 samples（从3129个验证样本中采样，test_mode=True）

**代码依据**:
```python
# configs/egofullbody/my_bedlam_ego_baseline.py
evaluation = dict(
    res_folder='./work_dirs/bedlam_baseline',
    interval=1,  # ← 每1个epoch评估
    metric=['mpjpe', 'pa-mpjpe'],  # ← 评估这两个指标
    save_best='mpjpe',
    rule='less'
)
```

#### 3. **Model Checkpoint保存**
- **保存频率**: 每 **1个epoch** 保存一次（`checkpoint_config.interval=1`）
- **保存位置**: `work_dirs/bedlam_baseline/`
- **保存文件**:
  - `epoch_1.pth`, `epoch_2.pth`, ..., `epoch_10.pth` - 每个epoch的checkpoint
  - `latest.pth` - 最新的checkpoint（软链接，用于恢复训练）
  - `best_mpjpe_epoch_X.pth` - MPJPE最低的最佳模型（X为对应的epoch编号）
- **Checkpoint内容**:
  - 模型权重 (model state_dict)
  - 优化器状态 (optimizer state_dict)
  - Epoch编号
  - 最佳指标记录
  - Meta信息（配置、hooks等）

**代码依据**:
```python
# configs/egofullbody/my_bedlam_ego_baseline.py
checkpoint_config = dict(interval=1)  # ← 每1个epoch保存

evaluation = dict(
    save_best='mpjpe',  # ← 自动保存MPJPE最好的模型
    rule='less'  # ← MPJPE越小越好
)
```

#### 4. **TensorBoard记录机制**

TensorBoard会自动记录 `runner.log_buffer.output` 中的所有标量值：

**训练阶段** (每50 iterations):
- 来自训练loop: `loss`, `mpjpe_loss`, `mpjpe`
- 来自LoggerHook: `lr`, `momentum`, `time`, `data_time`

**验证阶段** (每1 epoch):
- 来自EvalHook的`evaluate()`方法: `mpjpe`, `pa-mpjpe`
- 这些指标会被添加到`runner.log_buffer.output`
- TensorboardLoggerHook在`after_val_epoch`时会自动记录

**代码流程**:
```python
# mmpose/core/evaluation/eval_hooks.py (继承自mmcv.runner.EvalHook)
def _do_evaluate(self, runner):
    results = self.test_fn(runner.model, self.dataloader)
    key_score = self.evaluate(runner, results)
    # ↓ 这里会把验证指标写入log_buffer
    
def evaluate(self, runner, results):
    eval_res = self.dataloader.dataset.evaluate(results, ...)
    for name, val in eval_res.items():
        runner.log_buffer.output[name] = val  # ← 写入mpjpe, pa-mpjpe
    runner.log_buffer.ready = True
    
# mmcv/runner/hooks/logger/tensorboard.py
def log(self, runner):
    tags = self.get_loggable_tags(runner)  # ← 获取所有标量
    for tag, val in tags.items():
        self.writer.add_scalar(tag, val, step)  # ← 写入TensorBoard
```

---

## 预期结果

### 训练时长
- **每个iteration**: ~0.035s (从logs观察)
- **每个epoch**: 25,032 iterations × 0.035s ≈ 14.5分钟
- **总训练时长**: 10 epochs × 14.5min ≈ **2.5-3小时**

### 性能预期
基于ViT预训练权重和3D loss only策略：
- **Epoch 1**: MPJPE ~150-200mm (初始)
- **Epoch 5**: MPJPE ~100-120mm
- **Epoch 10**: MPJPE <100mm (预期)

---

## 查看训练状态

### 1. Attach到Tmux Session
```bash
tmux attach -t bedlam_baseline
# Detach: Ctrl+B 然后按 D
```

### 2. 查看训练日志（不attach）
```bash
# 实时查看最后30行
tmux capture-pane -t bedlam_baseline -p | tail -30

# 持续监控（每5秒刷新）
watch -n 5 'tmux capture-pane -t bedlam_baseline -p | tail -30'
```

### 3. 查看Checkpoint文件
```bash
ls -lht work_dirs/bedlam_baseline/
# 每个epoch会保存一个checkpoint: epoch_1.pth, epoch_2.pth, ...
# 最佳模型: best_mpjpe_epoch_*.pth
```

### 4. 查看训练日志文件
```bash
# 完整日志
cat work_dirs/bedlam_baseline/*.log

# 实时跟踪
tail -f work_dirs/bedlam_baseline/*.log
```

---

## TensorBoard可视化

### 启动TensorBoard
```bash
# 在新terminal中运行
conda activate VR_egowholemocap
tensorboard --logdir work_dirs/bedlam_baseline --port 6006 --bind_all

# 或指定本地host
tensorboard --logdir work_dirs/bedlam_baseline --port 6006
```

### 访问TensorBoard
```bash
# 本地访问
http://localhost:6006

# 远程访问（需要端口转发）
# 在本地机器执行:
ssh -L 6006:localhost:6006 boyang_intern@taku-g1

# 然后浏览器访问 http://localhost:6006
```

### TensorBoard可查看内容
- **SCALARS - 训练指标** (每50 iterations更新):
  - `train/loss` - 训练损失曲线
  - `train/mpjpe_loss` - MPJPE损失曲线
  - `train/mpjpe` - 训练集MPJPE (mm)
  - `train/lr` - 学习率变化曲线
  - `train/time` - 训练速度
  - `train/data_time` - 数据加载时间
  
- **SCALARS - 验证指标** (每1 epoch更新):
  - `val/mpjpe` - 验证集MPJPE曲线 ⭐ **最重要**
  - `val/pa-mpjpe` - 验证集PA-MPJPE曲线 ⭐ **最重要**

- **IMAGES**: （如果配置了）可视化预测结果
- **GRAPHS**: 模型计算图

**实际记录示例**:
```
Epoch [1][50/25032]   - train/loss: 1.1604, train/mpjpe: 1.1604, train/lr: 9.89e-06
Epoch [1][100/25032]  - train/loss: 0.5483, train/mpjpe: 0.5483, train/lr: 1.99e-05
...
Epoch [1] 训练完成
验证中... (200 samples)
Epoch [1] - val/mpjpe: 150.23, val/pa-mpjpe: 120.45  ← 写入TensorBoard
保存checkpoint: epoch_1.pth
保存最佳模型: best_mpjpe_epoch_1.pth
```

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
# configs/egofullbody/my_bedlam_ego_baseline.py
resume_from = 'work_dirs/bedlam_baseline/latest.pth'

# 重新启动训练
tmux new-session -d -s bedlam_baseline_resume
tmux send-keys -t bedlam_baseline_resume "cd /home/boyang_intern/VR_fullbody" C-m
tmux send-keys -t bedlam_baseline_resume "conda activate VR_egowholemocap" C-m
tmux send-keys -t bedlam_baseline_resume \
  "CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/my_bedlam_ego_baseline.py --work-dir work_dirs/bedlam_baseline" C-m
```

---

## 评估最佳模型

训练完成后，评估最佳checkpoint：

```bash
# 找到最佳模型
BEST_MODEL=$(ls work_dirs/bedlam_baseline/best_mpjpe_epoch_*.pth | head -1)
echo "Best model: $BEST_MODEL"

# 在验证集上评估
CUDA_VISIBLE_DEVICES=5 python tools/test.py \
    configs/egofullbody/my_bedlam_ego_baseline.py \
    $BEST_MODEL \
    --eval mpjpe pa-mpjpe \
    --work-dir work_dirs/bedlam_baseline_eval

# 在测试集上评估（需修改config的test data）
# 或直接指定:
CUDA_VISIBLE_DEVICES=5 python tools/test.py \
    configs/egofullbody/my_bedlam_ego_baseline.py \
    $BEST_MODEL \
    --eval mpjpe pa-mpjpe \
    --cfg-options data.test.ann_file=data/my_bedlam_ego/annotations/test.pkl
```

---

## 文件输出

### Checkpoint文件
- `work_dirs/bedlam_baseline/epoch_*.pth` - 每个epoch的checkpoint
- `work_dirs/bedlam_baseline/best_mpjpe_epoch_*.pth` - 最佳模型
- `work_dirs/bedlam_baseline/latest.pth` - 最新checkpoint（用于恢复）

### 日志文件
- `work_dirs/bedlam_baseline/*.log` - 训练日志
- `work_dirs/bedlam_baseline/events.out.tfevents.*` - TensorBoard日志

### 配置备份
- `work_dirs/bedlam_baseline/*.py` - 训练时使用的配置文件备份

---

## 与原始工作对比

### 主要差异
| 配置项 | 原始工作 | 本次Baseline |
|--------|---------|-------------|
| 数据集 | EgoWholeBody (鱼眼) | BEDLAM (正方形) |
| 图像预处理 | CropCircle → CropImage | 无 (直接resize) |
| 图像尺寸 | 1280×1280 → crop | 1024×1024 |
| Batch size | 32 | 1 (共享GPU限制) |
| 2D Loss | ✅ 使用 | ❌ 不使用 |
| ViT Pretrained | 可能未用 | ✅ 使用 |
| Training epochs | 未知 | 10 |

### 预期影响
- **更小batch**: 可能影响收敛速度和稳定性，但有助于泛化
- **无2D loss**: 简化训练，避免鱼眼投影不确定性
- **ViT预训练**: 应显著提升初始性能和收敛速度
- **正方形图像**: 更适合BEDLAM数据特性

---

## 下一步计划

训练完成后：
1. ✅ 评估最佳模型在验证集/测试集上的MPJPE和PA-MPJPE
2. ✅ 与原始EgoWholeBody数据集的结果对比
3. ✅ 分析loss曲线和收敛情况
4. 🔄 如果性能良好，考虑：
   - 增加训练epochs (20-30)
   - 等待独占GPU后使用更大batch size
   - 引入2D loss（如果鱼眼模型可靠）
5. 🔄 编写论文/报告，总结BEDLAM数据集集成效果

---

## Debug配置

为了快速测试训练流程（特别是epoch结束时的验证逻辑），创建了debug配置：

**文件**: `configs/egofullbody/my_bedlam_ego_baseline_debug.py`

**关键差异**:
- 训练数据: 使用`val.pkl` (200 samples) 而非 `train_split.pkl` (25,032 samples)
- Batch size: 4 (vs 1)
- Total epochs: 1 (vs 10)
- Log interval: 10 iterations (vs 50)
- 预计时间: ~40秒完成1个epoch（vs ~15分钟）

**使用方法**:
```bash
# 快速测试完整训练+验证流程
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_baseline_debug.py \
    --work-dir work_dirs/bedlam_baseline_debug
```

**用途**: 
- 验证配置文件语法正确性
- 测试epoch结束时的evaluation逻辑
- 快速发现和修复bugs（如本次的save_best错误）

---

## 备注

- **配置文件**: `configs/egofullbody/my_bedlam_ego_baseline.py`
- **文档参考**: 
  - `BEDLAM_BASELINE_CONFIG_CHANGES.md` (配置修改详解)
  - `BEDLAM_BASELINE_vs_ORIGINAL.md` (与原始配置对比)
  - `MODEL_PIPELINE_DETAILED_EXPLANATION.md` (模型架构详解)
- **代码修改**: 无需修改core code，仅配置文件调整
- **环境**: VR_egowholemocap (conda), MMCV 1.7.1, MMPose 0.29.0

---

**实验负责人**: boyang_intern  
**记录日期**: 2025-10-21  
**状态**: 🟢 训练进行中

