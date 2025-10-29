# BEDLAM Dual View 训练快速启动指南

## 🚀 快速启动

### 1. 启动训练

```bash
# 使用GPU #5（默认）
bash scripts/run_bedlam_dual_training.sh

# 使用其他GPU
bash scripts/run_bedlam_dual_training.sh 2

# 使用多GPU
bash scripts/run_bedlam_dual_training.sh 0,1,2,3
```

### 2. 监控训练

```bash
# 方法1: Attach到tmux session
tmux attach -t bedlam_dual_train
# 退出: Ctrl+B 然后按 D

# 方法2: 实时查看日志（不attach）
watch -n 5 'tmux capture-pane -t bedlam_dual_train -p | tail -30'

# 方法3: 查看日志文件
tail -f work_dirs/bedlam_dual_view_train/*.log
```

### 3. 启动TensorBoard

```bash
# 新开一个terminal
conda activate VR_egowholemocap
tensorboard --logdir work_dirs/bedlam_dual_view_train --port 6007 --bind_all

# 浏览器访问
# 本地: http://localhost:6007
# 远程: ssh -L 6007:localhost:6007 boyang_intern@taku-g1
```

---

## 📊 关键配置总结

| 项目 | 值 | 说明 |
|-----|---|------|
| **Total Epochs** | 60 | 长期训练 |
| **Batch Size** | 1 | 低显存配置 |
| **Learning Rate** | 1e-4 | Adam优化器 |
| **LR Decay** | Step [30, 50] | 两次衰减 |
| **Checkpoint** | 每1 epoch | 频繁保存 |
| **Evaluation** | 每1 epoch | 频繁评估 |
| **Log Interval** | 每50 iterations | TensorBoard |
| **Metrics** | MPJPE, PA-MPJPE | 与baseline对齐 |

---

## 📁 重要文件位置

```
work_dirs/bedlam_dual_view_train/
├── epoch_1.pth, epoch_2.pth, ...     # 每个epoch的checkpoint
├── best_mpjpe_epoch_X.pth             # 最佳模型
├── latest.pth                         # 最新checkpoint（恢复用）
├── *.log                              # 训练日志
└── events.out.tfevents.*              # TensorBoard日志
```

---

## 🔍 训练监控要点

### TensorBoard关键曲线

**训练阶段（每50 iterations）:**
- ✅ `train/loss_total` - 应该稳定下降
- ✅ `train/loss_joints_3d_mpjpe` - 3D joint loss，核心指标
- ✅ `train/loss_body_pose` - Body pose参数loss
- ✅ `train/lr` - 学习率衰减（epoch 30, 50）

**验证阶段（每1 epoch）:**
- ⭐ `val/mpjpe` - **最重要**，应该持续下降
- ⭐ `val/pa-mpjpe` - **最重要**，Procrustes对齐MPJPE

### 预期性能趋势

```
Epoch 1-10:  MPJPE 150→100mm  (快速下降，接近baseline)
Epoch 10-30: MPJPE 100→80mm   (稳定提升，超越baseline)
Epoch 30-60: MPJPE 80→<70mm   (精细调优，达到最佳)
```

---

## ⚠️ 常见问题

### 1. OOM (Out of Memory)

**症状**: 训练中断，显示CUDA out of memory

**解决方案**:
```python
# 修改 configs/egofullbody/bedlam_dual_view_train.py
data = dict(
    samples_per_gpu=1,  # 已经是最小值
    ...
)

# 如果仍然OOM，启用gradient checkpointing
pov_backbone=dict(
    ...
    use_checkpoint=True,  # 改为True
)
third_backbone=dict(
    ...
    use_checkpoint=True,  # 改为True
)
```

### 2. Loss不下降

**症状**: 训练loss在前几个epoch后不再下降

**可能原因**:
1. 学习率过高/过低
2. Loss权重不合理
3. 数据问题

**解决方案**:
```bash
# 1. 检查学习率曲线
# 在TensorBoard中查看 train/lr

# 2. 调整loss权重
# 修改 configs/egofullbody/bedlam_dual_view_train.py
smplx_head=dict(
    ...
    joint_loss_weight=10.0,  # 尝试调整这个值（5.0-20.0）
)

# 3. 检查数据
python tools/analysis/browse_dataset.py \
    configs/egofullbody/bedlam_dual_view_train.py
```

### 3. 训练速度慢

**症状**: 每个iteration超过0.1秒

**解决方案**:
```python
# 1. 增加DataLoader workers
data = dict(
    workers_per_gpu=4,  # 从2增加到4
    ...
)

# 2. 禁用validation中的部分操作
# 3. 使用更快的GPU
```

### 4. 验证集MPJPE为0或异常值

**症状**: val/mpjpe显示0或非常大的值

**解决方案**:
```bash
# 检查dataset的evaluate方法是否正确实现
# 查看 mmpose/datasets/bedlam_dual_view_dataset.py

# 手动运行evaluate测试
python tools/test.py \
    configs/egofullbody/bedlam_dual_view_train.py \
    work_dirs/bedlam_dual_view_train/epoch_1.pth \
    --eval mpjpe pa-mpjpe
```

---

## 🛑 停止训练

### 方法1: 优雅停止（推荐）
```bash
# 1. Attach到session
tmux attach -t bedlam_dual_train

# 2. 按 Ctrl+C
# 训练会保存latest.pth然后退出

# 3. Detach
# Ctrl+B 然后按 D
```

### 方法2: 强制终止
```bash
# 直接杀死session（不推荐，可能不保存checkpoint）
tmux kill-session -t bedlam_dual_train
```

---

## 🔄 恢复训练

```bash
# 1. 修改配置文件
# configs/egofullbody/bedlam_dual_view_train.py
resume_from = 'work_dirs/bedlam_dual_view_train/latest.pth'

# 2. 重新启动
bash scripts/run_bedlam_dual_training.sh 5 bedlam_dual_resume
```

---

## 📈 与Baseline对比

### 启动时间点对比

| 模型 | 启动时间 | 预期完成时间 | 状态 |
|-----|---------|-------------|------|
| **Baseline** | 2025-10-21 02:31 | ~05:00 (10 epochs) | ✅ 已完成/进行中 |
| **Dual View** | 待定 | 待定 (60 epochs) | 🟡 准备启动 |

### 性能对比目标

```
Epoch 10:
- Baseline:  ~100mm (3小时)
- Dual View: ~100-120mm (预计X小时) ← 应该接近

Epoch 60 (Dual View only):
- Target: <80mm ← 应该显著超越baseline
```

---

## 📝 实验记录

详细的训练过程和结果记录在:
- `BEDLAM_DUAL_VIEW_EXPERIMENT_LOG.md` - 实验日志
- `BEDLAM_DUAL_VIEW_IMPLEMENTATION_DETAILS.md` - 实现细节
- `work_dirs/bedlam_dual_view_train/*.log` - 训练日志

---

## 💡 Tips

1. **定期检查TensorBoard**: 每隔几个小时查看一次，确保loss正常下降
2. **保存关键epoch**: 如果某个epoch效果特别好，手动备份checkpoint
3. **GPU使用监控**: 定期运行`nvidia-smi`确保GPU正常工作
4. **磁盘空间**: 60个epoch会产生大量checkpoint，确保磁盘空间充足
5. **与Baseline对比**: 在epoch 10时做一次对比，看是否在正确的轨道上

---

**准备就绪！现在可以启动训练了！**

```bash
bash scripts/run_bedlam_dual_training.sh
```
