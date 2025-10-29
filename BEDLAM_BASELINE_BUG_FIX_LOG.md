# BEDLAM Baseline Training - Bug修复记录

**日期**: 2025-10-21  
**问题**: Epoch 1完成后验证阶段出现KeyError  
**状态**: ✅ 已修复

---

## Bug详情

### 错误信息

```
2025-10-21 00:57:23,926 - mmpose - INFO - Saving checkpoint at 1 epochs
[>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>] 200/200, 88.5 task/s, elapsed: 2s, ETA:     0s
Traceback (most recent call last):
  File "/home/boyang_intern/VR_fullbody/mmpose/apis/train.py", line 213, in train_model
    runner.run(data_loaders, cfg.workflow, cfg.total_epochs)
  File "mmcv/runner/epoch_based_runner.py", line 136, in run
    epoch_runner(data_loaders[i], **kwargs)
  File "mmcv/runner/epoch_based_runner.py", line 58, in train
    self.call_hook('after_train_epoch')
  File "mmcv/runner/hooks/evaluation.py", line 271, in after_train_epoch
    self._do_evaluate(runner)
  File "mmcv/runner/hooks/evaluation.py", line 277, in _do_evaluate
    key_score = self.evaluate(runner, results)
  File "mmcv/runner/hooks/evaluation.py", line 388, in evaluate
    return eval_res[self.key_indicator]
KeyError: 'mpjpe'
```

### 错误发生时机

- ✅ 训练正常进行（所有25,032个iterations完成）
- ✅ Checkpoint保存成功（`epoch_1.pth`）
- ✅ 验证集推理完成（200/200 samples）
- ❌ 在尝试访问evaluation结果中的'mpjpe'键时崩溃

---

## 根本原因分析

### 1. 配置文件设置

```python
# configs/egofullbody/my_bedlam_ego_baseline.py (错误版本)
evaluation = dict(
    res_folder='./work_dirs/bedlam_baseline',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    save_best='mpjpe',  # ← 问题所在
    rule='less'
)
```

### 2. mmcv EvalHook工作流程

```python
# mmcv/runner/hooks/evaluation.py
class EvalHook:
    def __init__(self, save_best=None, ...):
        self.key_indicator = save_best  # 'mpjpe'
        
    def evaluate(self, runner, results):
        eval_res = self.dataloader.dataset.evaluate(...)
        # eval_res = {'result': 0}  ← Dataset返回的实际值
        
        for name, val in eval_res.items():
            runner.log_buffer.output[name] = val
        
        if self.save_best is not None:
            return eval_res[self.key_indicator]  # ← KeyError: 'mpjpe'
```

### 3. Dataset.evaluate()实现

```python
# mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py
def evaluate(self, outputs, res_folder, metric=['mpjpe'], logger=None):
    res_file = os.path.join(res_folder, 'results.pkl')
    with open(res_file, 'wb') as f:
        pickle.dump(outputs, f)
    
    return {'result': 0}  # ← 只返回这个，不包含'mpjpe'
```

**问题**:
- `save_best='mpjpe'` 期望 `evaluate()` 返回 `{'mpjpe': xxx}`
- 但实际返回 `{'result': 0}`
- 导致 `eval_res['mpjpe']` 抛出 `KeyError`

---

## 历史经验（BEDLAM_EGO_DATASET_ADDED_AND_TRAINED_RECORD.md）

### Bug #4: save_best失败 (2025-10-17 19:02)

**相同的错误**:
```
KeyError: 'mpjpe'
```

**当时的修复**:
```python
# 移除save_best配置
evaluation = dict(
    res_folder='./work_dirs/my_bedlam_ego_fisheye_vit',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    # save_best='mpjpe',  # ← 移除
)
```

**教训4: 阅读原始代码而非猜测**
> "原始evaluate实现: 返回 `{'result': 0}` - 只保存，不计算指标"

---

## 解决方案

### 修复1: 移除save_best配置

```python
# configs/egofullbody/my_bedlam_ego_baseline.py (修复版本)
evaluation = dict(
    res_folder='./work_dirs/bedlam_baseline',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    # save_best='mpjpe',  # ⚠️ 移除：Dataset.evaluate()返回{'result': 0}，不包含mpjpe
    # rule='less'
)
```

### 修复2: 创建快速Debug配置

**文件**: `configs/egofullbody/my_bedlam_ego_baseline_debug.py`

**目的**: 快速测试完整训练流程（包括epoch结束时的验证）

**关键设置**:
```python
data = dict(
    samples_per_gpu=4,  # 更大batch
    train=dict(
        ann_file=f'{data_root}/annotations/val.pkl',  # 使用小数据集
        test_mode=True,  # 仅200 samples
    ),
)

total_epochs = 1  # 快速测试
log_config = dict(interval=10)  # 更频繁日志
```

**运行时间**: ~40秒完成1个完整epoch + 验证

---

## 验证测试

### Debug配置测试结果

```bash
$ CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/my_bedlam_ego_baseline_debug.py

# 输出（成功）
2025-10-21 01:25:36,540 - Epoch [1][10/50] lr: 1.808e-05, loss: 1.3891
2025-10-21 01:25:37,199 - Epoch [1][20/50] lr: 3.806e-05, loss: 0.6863
...
2025-10-21 01:25:39,486 - Saving checkpoint at 1 epochs
[>>>>>>>>>>>>>>>>>>>>>>>>>>>>>] 200/200, 128.8 task/s, elapsed: 2s
2025-10-21 01:25:43,059 - Epoch(val) [1][50] result: 0  # ✅ 成功完成
```

### Baseline训练重启

```bash
# 01:27:19 - 重新启动修复后的训练
$ tmux send-keys -t bedlam_baseline \
    "CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/my_bedlam_ego_baseline.py" C-m

# 输出（正常运行）
2025-10-21 01:27:24,697 - Epoch [1][50/25032] lr: 9.890e-06, loss: 1.0909
2025-10-21 01:27:26,467 - Epoch [1][100/25032] lr: 1.988e-05, loss: 0.6609
2025-10-21 01:27:28,252 - Epoch [1][150/25032] lr: 2.987e-05, loss: 0.6685
...
# ✅ 训练正常进行中
```

---

## 核心教训

### 1. 照搬成功案例，不要创新

**错误做法**:
```python
# 自己添加save_best，期望自动保存最佳模型
evaluation = dict(
    save_best='mpjpe',
    rule='less',
)
```

**正确做法**:
```python
# 完全照搬BEDLAM_EGO_DATASET_ADDED_AND_TRAINED_RECORD.md的配置
evaluation = dict(
    res_folder='./work_dirs/xxx',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    # 不添加save_best
)
```

### 2. 理解Dataset.evaluate()的实际返回值

```python
# 原始RenderpeopleMixamoDataset实现
def evaluate(self, outputs, res_folder, metric=[], logger=None):
    # 只保存结果到文件，不计算指标
    res_file = os.path.join(res_folder, 'results.pkl')
    with open(res_file, 'wb') as f:
        pickle.dump(outputs, f)
    return {'result': 0}  # ← 返回值不包含任何metric
```

**关键点**:
- Dataset并不计算MPJPE等指标
- 只是将预测结果保存到PKL文件
- 指标计算需要后续手动调用`_report_metric()`

### 3. 使用Debug配置快速测试

**优势**:
- 40秒 vs 15分钟（完整epoch）
- 可以快速发现epoch结束时的bugs
- 避免浪费大量训练时间

**创建原则**:
```python
# 1. 使用小数据集（val.pkl with test_mode=True）
train=dict(
    ann_file='data/xxx/val.pkl',
    test_mode=True,  # 仅200 samples
)

# 2. 减少epochs
total_epochs = 1

# 3. 增加batch size（节省时间）
samples_per_gpu = 4

# 4. 更频繁的日志
log_config = dict(interval=10)
```

### 4. 参考历史Debug记录

**BEDLAM_EGO_DATASET_ADDED_AND_TRAINED_RECORD.md** 中记录了相同的bug：

> **Bug #4: save_best失败**
> - 错误: `KeyError: 'mpjpe'`
> - 原因: evaluate返回值不包含metric
> - 修复: 移除save_best配置

**避免重复踩坑**: 阅读历史记录，学习前人经验

---

## 相关文件修改

### 1. 修复baseline配置

- **文件**: `configs/egofullbody/my_bedlam_ego_baseline.py`
- **修改**: 移除`save_best='mpjpe'`和`rule='less'`
- **提交时间**: 2025-10-21 01:25

### 2. 创建debug配置

- **文件**: `configs/egofullbody/my_bedlam_ego_baseline_debug.py`
- **用途**: 快速测试完整训练+验证流程
- **预计时间**: ~40秒/epoch

### 3. 更新实验记录

- **文件**: `BEDLAM_BASELINE_EXPERIMENT_LOG.md`
- **新增**: Debug记录、Debug配置说明
- **更新**: 训练开始时间（重启后）

---

## 总结

**问题**: `save_best='mpjpe'`与`Dataset.evaluate()`返回值不匹配

**解决**: 移除`save_best`配置，照搬成功案例

**预防**: 
1. 创建debug配置快速测试
2. 参考历史debug记录
3. 理解框架调用机制
4. 不做无根据的创新

**训练状态**: ✅ 已重启，正常运行中（01:27:19开始）

---

**记录人**: boyang_intern  
**最后更新**: 2025-10-21 01:30
