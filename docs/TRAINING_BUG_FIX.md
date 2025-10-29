# BEDLAM训练问题修复记录

## 🐛 问题描述

**时间**: 2025-10-17 02:00
**现象**: 训练在第1个epoch完成后（783/783 iterations），在评估阶段崩溃

**错误信息**:
```
Traceback (most recent call last):
  File "/home/boyang_intern/VR_fullbody/tools/train.py", line 201, in <module>
    main()
  ...
  File "/home/boyang_intern/miniconda3/envs/VR_egowholemocap/lib/python3.9/site-packages/mmcv/runner/hooks/evaluation.py", line 367, in evaluate
    eval_res = self.dataloader.dataset.evaluate(
```

---

## 🔍 问题根因

### 函数签名不匹配

**位置**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py` 第295-309行

**原因**: `keypoint_mpjpe()` 函数需要3个位置参数，但我们只传了2个

#### `keypoint_mpjpe` 函数签名（正确）:
```python
def keypoint_mpjpe(pred, gt, mask, alignment='none'):
    """
    Args:
        pred (np.ndarray): [N, K, C] 预测的关节位置
        gt (np.ndarray): [N, K, C] Ground truth关节位置
        mask (np.ndarray): [N, K] 关节可见性mask
        alignment (str): 对齐方式
    """
```

#### 我们的调用（错误）:
```python
# ❌ 缺少mask参数
eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, alignment='none')
eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, alignment='procrustes')
```

---

## ✅ 修复方案

### 添加mask参数

**文件**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`

**修改内容**:

```python
# 创建mask（所有关节都可见）
mask = np.ones((len(pred_joints_3d), len(pred_joints_3d[0])), dtype=bool)

# 修复后的调用
if metric_name == 'mpjpe':
    eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, mask, alignment='none')
elif metric_name == 'pa-mpjpe':
    eval_res = keypoint_mpjpe(
        pred_joints_3d,
        gt_joints_3d,
        mask,
        alignment='procrustes'
    )
elif metric_name == 'ba-mpjpe':
    eval_res = keypoint_mpjpe(
        pred_joints_3d,
        gt_joints_3d,
        mask,
        alignment='bone_length'
    )
```

**说明**: 
- 创建全True的mask，表示所有关节都可见
- Shape: `(N, K)` 其中N=样本数，K=关节数(15)
- BEDLAM数据集所有关节都有ground truth，所以全部设为可见

---

## 🧪 验证

### 修复前的训练日志
```
2025-10-17 01:59:56,514 - Epoch [1][750/783]    lr: 1.000e-04, loss: 0.5174
2025-10-17 02:00:05,685 - Saving checkpoint at 1 epochs
[>>>>>>>>>>>>>>>>>>>>] 200/200, 154.4 task/s
Traceback (most recent call last):  ❌ 崩溃
```

### 修复后的训练日志
```
2025-10-17 15:12:15,106 - Epoch [1][50/783]     lr: 9.890e-06, loss: 1.0439
2025-10-17 15:12:29,103 - Epoch [1][100/783]    lr: 1.988e-05, loss: 0.5408
✅ 训练正常进行中
```

---

## 📝 相关知识点

### 为什么需要mask？

1. **处理遮挡**: 真实场景中某些关节可能被遮挡，不应参与误差计算
2. **处理不可见关节**: 某些数据集只标注了部分关节
3. **灵活性**: 可以选择性地评估特定关节的性能

### BEDLAM数据集的特点

- ✅ 所有15个mo2cap2关节都有标注
- ✅ 合成数据，无遮挡问题
- ✅ 所以mask可以全部设为True

---

## 🔄 训练恢复

**新训练开始时间**: 2025-10-17 15:11
**tmux会话**: `bedlam_training`
**状态**: ✅ 正常运行

### 查看训练进度
```bash
tmux attach -t bedlam_training
```

---

## 🎯 经验总结

1. **仔细检查函数签名**: 调用第三方函数时，确认所有必需参数
2. **阅读函数文档**: `keypoint_mpjpe` 的docstring明确说明了mask参数的用途
3. **测试评估逻辑**: 在完整训练前，应该先测试一个epoch包含评估的完整流程
4. **参考原始代码**: 查看原始的Mo2Cap2数据集是如何调用评估函数的

---

## 📊 预计影响

- **延迟时间**: 约40分钟（重新训练第1个epoch）
- **数据损失**: 无（checkpoint未保存）
- **性能影响**: 无（修复的是bug，不影响模型性能）

---

**修复完成时间**: 2025-10-17 15:12
**下次检查点**: Epoch 1完成后，验证评估是否成功

---

## 🐛 问题2: evaluate()缺少res_folder参数

**时间**: 2025-10-17 15:15
**现象**: 添加mask后训练继续，但在评估阶段再次崩溃

**错误信息**:
```
TypeError: evaluate() missing 1 required positional argument: 'res_folder'
```

### 问题根因

mmcv的evaluation hook调用dataset.evaluate()时，只传递了:
- `results` (预测结果)
- `logger` (日志对象)
- `**self.eval_kwargs` (配置中的额外参数)

但我们的函数签名要求 `res_folder` 是必需参数：
```python
def evaluate(self, outputs, res_folder, metric=['mpjpe', 'pa-mpjpe'], logger=None):
```

而配置中没有指定 `res_folder`，导致mmcv无法传递这个参数。

### 修复方案

将 `res_folder` 改为可选参数，并提供默认值：

```python
def evaluate(self, outputs, res_folder=None, metric=['mpjpe', 'pa-mpjpe'], logger=None):
    """评估函数"""
    # 如果没有提供res_folder，使用临时目录
    if res_folder is None:
        import tempfile
        res_folder = tempfile.mkdtemp()
    
    res_file = os.path.join(res_folder, 'results.pkl')
    # ... 后续代码
```

**修复完成时间**: 2025-10-17 15:30
**最终训练**: GPU:5, tmux会话 `bedlam_training`
