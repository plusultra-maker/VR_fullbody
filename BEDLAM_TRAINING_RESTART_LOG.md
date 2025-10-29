# BEDLAM Baseline 训练重启记录

## 📅 重启信息

**重启时间**: 2025-10-21 02:31:00  
**重启原因**: 修复evaluate()方法，使其返回真实的MPJPE指标而非固定的0  
**GPU**: NVIDIA RTX 4090 #5  
**Tmux Session**: `bedlam_baseline`  

## 🔧 修复内容

### Bug描述
之前的训练（epoch 1-4）中，验证集评估始终显示 `result: 0`，原因是：
```python
def evaluate(self, outputs, res_folder, metric=['mpjpe', 'pa-mpjpe'], logger=None):
    # 只保存文件，然后返回固定的0
    res_file = os.path.join(res_folder, 'results.pkl')
    with open(res_file, 'wb') as f:
        pickle.dump(outputs, f)
    return {'result': 0}  # ❌ 问题：没有计算真实指标
```

### 修复方案
重写了 `MyBedlamEgoDataset` 的两个方法：

1. **`evaluate()`**: 调用 `_report_metric()` 计算每个指标并返回真实值
2. **`_report_metric()`**: 从 `outputs` 中提取预测和GT，计算MPJPE

详细修复过程见: `BEDLAM_EVALUATE_BUG_FIX.md`

### 验证测试
使用debug配置测试成功：
```
Epoch(val) [1][50]  mpjpe: 0.6604, pa-mpjpe: 0.1728
```
✅ 修复成功！现在可以看到真实的MPJPE指标了。

## 📁 训练目录管理

### 旧训练备份
```bash
work_dirs/bedlam_baseline_old_no_metrics/
├── epoch_1.pth  # 完成于 01:42
├── epoch_2.pth  # 完成于 01:58  
├── epoch_3.pth  # 完成于 02:13
├── epoch_4.pth  # 完成于 02:29
├── latest.pth -> epoch_4.pth
└── 20251021_012715.log  # 所有验证结果都是 "result: 0"
```

**注意**: 这些checkpoint虽然可用，但训练日志中的验证指标全为0，无法评估实际性能。

### 新训练目录
```bash
work_dirs/bedlam_baseline/
├── 20251021_023056.log  # 新的训练日志（使用修复后的代码）
└── (epoch checkpoints将在epoch结束后保存)
```

## 📊 当前训练状态

**开始时间**: 2025-10-21 02:30:56  
**当前进度**: Epoch 1, iteration ~6150/25032 (约24.6%)  
**预计完成时间**: ~02:32:10 (约2.5小时后完成epoch 1)  

**训练Loss示例** (最新50条平均):
```
Epoch [1][6150/25032] 
  lr: 1.000e-04
  mpjpe_loss: 0.5867
  loss: 0.5867
  time: 0.035s/iter
  memory: 1942MB
```

**关键观察**:
- Loss在0.5-0.7之间波动（正常范围，未训练的初始模型）
- 每个iteration约0.035秒（非常快，batch=1）
- 显存占用稳定在1942MB（安全范围，GPU有24GB）

## ✅ 修复验证清单

- [x] `evaluate()` 方法已修复，返回真实指标字典
- [x] `_report_metric()` 方法已重写，正确提取预测和GT
- [x] Debug配置测试成功（mpjpe: 0.6604, pa-mpjpe: 0.1728）
- [x] 旧训练目录已备份到 `bedlam_baseline_old_no_metrics/`
- [x] 新训练已启动，使用修复后的代码
- [x] 实验记录文档已更新 (`BEDLAM_BASELINE_EXPERIMENT_LOG.md`)
- [x] Bug修复文档已创建 (`BEDLAM_EVALUATE_BUG_FIX.md`)

## 📈 预期结果

第一个epoch完成后（~02:32），应该能在日志中看到：
```
Epoch(val) [1][200]  mpjpe: X.XXXX, pa-mpjpe: Y.YYYY
```

而不是之前的：
```
Epoch(val) [1][100]  result: 0
```

## 🎯 后续监控

1. **等待epoch 1完成**: 查看验证指标是否正常显示
2. **检查TensorBoard**: 确认 `val/mpjpe` 和 `val/pa-mpjpe` 曲线出现
3. **验证checkpoint保存**: 确认 `epoch_1.pth` 正常保存
4. **观察loss曲线**: 随着训练进行，loss应该逐渐下降

## 📝 命令备忘

```bash
# 查看训练状态
tmux attach -t bedlam_baseline

# 查看最新日志
tail -f work_dirs/bedlam_baseline/20251021_023056.log

# 查看GPU使用情况
nvidia-smi

# 查看训练进程
ps aux | grep "train.py.*my_bedlam_ego_baseline.py"

# 启动TensorBoard
tensorboard --logdir work_dirs/bedlam_baseline --port 6006
```

## 🔗 相关文档

- `BEDLAM_EVALUATE_BUG_FIX.md` - 详细的bug修复记录
- `BEDLAM_BASELINE_EXPERIMENT_LOG.md` - 完整的实验记录
- `MY_BEDLAM_TRAINING_GUIDE.md` - 训练指南
- `configs/egofullbody/my_bedlam_ego_baseline.py` - 训练配置文件
- `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py` - 修复后的数据集类
