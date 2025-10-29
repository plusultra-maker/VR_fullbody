# BEDLAM Dataset Evaluate() Bug Fix 记录

## 📋 问题概述

**发现时间**: 2025-10-21 02:00  
**问题描述**: BEDLAM baseline训练中，验证集评估结果始终显示 `result: 0`，无法看到真实的MPJPE指标  
**影响范围**: `MyBedlamEgoDataset` 的 `evaluate()` 方法

## 🐛 Bug详情

### 症状
训练日志中每个epoch的验证结果都是：
```
2025-10-21 01:42:31,578 - mmpose - INFO - Epoch(val) [1][100]	result: 0
2025-10-21 01:58:03,863 - mmpose - INFO - Epoch(val) [2][100]	result: 0
2025-10-21 02:13:36,105 - mmpose - INFO - Epoch(val) [3][100]	result: 0
```

### 根本原因

**文件**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`

**问题代码** (Line 210-217):
```python
def evaluate(self, outputs, res_folder, metric=['mpjpe', 'pa-mpjpe'], logger=None):
    """Evaluate 3D keypoint results."""
    
    res_file = os.path.join(res_folder, 'results.pkl')
    with open(res_file, 'wb') as f:
        pickle.dump(outputs, f)
    
    return {'result': 0}  # ⚠️ 问题：直接返回固定值0，没有计算真实指标！
```

**问题分析**:
1. `evaluate()` 方法只是将outputs保存到pickle文件
2. 然后直接返回一个固定的字典 `{'result': 0}`
3. 从未调用 `_report_metric()` 来计算真实的MPJPE值
4. MMCV的EvalHook期望得到真实的指标字典（如 `{'mpjpe': 123.45, 'pa-mpjpe': 67.89}`）

## 🔧 解决方案

### 修复步骤

参考了正确实现的 `mocap_studio_dataset.py` (lines 154-220)，重写了两个方法：

#### 1. 修复 `evaluate()` 方法

**修复后代码** (Line 210-228):
```python
def evaluate(self, outputs, res_folder, metric=['mpjpe', 'pa-mpjpe'], logger=None):
    """Evaluate 3D keypoint results."""
    
    # 保存结果到文件
    res_file = os.path.join(res_folder, 'results.pkl')
    with open(res_file, 'wb') as f:
        pickle.dump(outputs, f)
    
    # 确保metric是列表
    metrics = metric if isinstance(metric, list) else [metric]
    
    # 计算每个指标
    evaluation_results = {}
    for metric_name in metrics:
        eval_res = self._report_metric(outputs, metric_name)
        evaluation_results.update(eval_res)
    
    return evaluation_results  # ✅ 返回真实的指标字典
```

**改进点**:
- ✅ 遍历所有请求的指标
- ✅ 调用 `_report_metric()` 计算每个指标的真实值
- ✅ 返回包含所有指标的字典（如 `{'mpjpe': X, 'pa-mpjpe': Y}`）

#### 2. 重写 `_report_metric()` 方法

**原始代码** (Line 230-244):
```python
def _report_metric(self, res_file, metric='mpjpe'):
    """Report metric."""
    
    # 读取保存的结果
    with open(res_file, 'rb') as f:
        outputs = pickle.load(f)
    
    # 提取预测和真值
    preds = []
    gts = []
    for output in outputs:
        # ⚠️ 问题：错误的字段名，forward_test返回的是'keypoints_pred'不是'preds'
        preds.append(output['preds'])  
        gts.append(output['target'])
    
    # ... (后续计算)
```

**修复后代码** (Line 230-291):
```python
def _report_metric(self, result_list, metric='mpjpe'):
    """Report metric.
    
    Args:
        result_list (list): List of prediction results from forward_test.
            Each item contains:
            - 'keypoints_pred': (N, K, 3) predicted 3D joints
            - 'img_metas': list of meta info dicts
        metric (str): Metric name ('mpjpe' or 'pa-mpjpe')
    
    Returns:
        dict: {metric_name: value}
    """
    
    # 收集所有预测和真值
    all_preds = []
    all_gts = []
    all_visible = []
    
    for pred in result_list:
        # 提取预测的3D关节点 (来自forward_test的输出)
        pred_joints_3d = pred['keypoints_pred']  # ✅ 正确字段名
        
        # 提取对应的meta信息（包含GT）
        img_metas = pred['img_metas']
        
        # 处理batch中的每个样本
        for i, meta in enumerate(img_metas):
            # 从meta中提取GT 3D关节点
            gt_joints_3d = meta['keypoints_3d']  # (K, 3)
            gt_visible = meta['keypoints_3d_visible']  # (K, 3) or (K,)
            
            # 确保是numpy数组
            if isinstance(pred_joints_3d, torch.Tensor):
                pred_np = pred_joints_3d[i].cpu().numpy()
            else:
                pred_np = pred_joints_3d[i]
            
            if isinstance(gt_joints_3d, torch.Tensor):
                gt_np = gt_joints_3d.cpu().numpy()
            else:
                gt_np = gt_joints_3d
            
            if isinstance(gt_visible, torch.Tensor):
                vis_np = gt_visible.cpu().numpy()
            else:
                vis_np = gt_visible
            
            # 确保visible是 (K, 3) 形状
            if vis_np.ndim == 1:
                vis_np = np.tile(vis_np[:, None], (1, 3))
            
            all_preds.append(pred_np)
            all_gts.append(gt_np)
            all_visible.append(vis_np)
    
    # 转换为numpy数组
    all_preds = np.array(all_preds)  # (N, K, 3)
    all_gts = np.array(all_gts)      # (N, K, 3)
    all_visible = np.array(all_visible)  # (N, K, 3)
    
    # 计算MPJPE（使用visibility mask）
    if metric == 'mpjpe':
        # 普通MPJPE（无对齐）
        mpjpe = keypoint_mpjpe(
            all_preds, all_gts, all_visible,
            alignment='none'
        )
        return {metric: mpjpe}
    
    elif metric == 'pa-mpjpe':
        # Procrustes Aligned MPJPE
        pa_mpjpe = keypoint_mpjpe(
            all_preds, all_gts, all_visible,
            alignment='procrustes'
        )
        return {metric: pa_mpjpe}
    
    else:
        raise KeyError(f'Unsupported metric: {metric}')
```

**改进点**:
- ✅ 直接接收 `result_list` 参数（不再从文件读取）
- ✅ 使用正确的字段名 `'keypoints_pred'` 和 `'img_metas'`（匹配 `Egocentric3DPoseEstimator.forward_test()` 的输出）
- ✅ 从 `img_metas` 中提取GT数据（`keypoints_3d`, `keypoints_3d_visible`）
- ✅ 处理 `torch.Tensor` 和 `numpy` 类型转换
- ✅ 处理 `visible` 的维度（从 (K,) 扩展到 (K, 3)）
- ✅ 使用 `keypoint_mpjpe()` 函数正确计算MPJPE指标

### 关键理解

**数据流**:
```
Model.forward_test()
    ↓
返回: {'keypoints_pred': pred, 'img_metas': img_metas}
    ↓
Dataset.evaluate(outputs, ...)
    ↓
遍历 outputs 中的每个预测结果
    ↓
Dataset._report_metric(outputs, metric)
    ↓
从 outputs[i]['keypoints_pred'] 提取预测
从 outputs[i]['img_metas'][j]['keypoints_3d'] 提取GT
    ↓
计算 MPJPE
    ↓
返回: {'mpjpe': X, 'pa-mpjpe': Y}
```

## ✅ 验证测试

### 测试配置
使用 `my_bedlam_ego_baseline_debug.py` 进行快速测试：
- 数据: 200 samples (val.pkl test_mode)
- Batch size: 4
- GPU: CUDA 4
- Epochs: 1

### 测试结果
```
2025-10-21 02:27:18,590 - mmpose - INFO - Epoch(val) [1][50]	mpjpe: 0.6603662371635437, pa-mpjpe: 0.1728
```

**✅ 修复成功！**
- MPJPE: 0.6604 米 (660.4 mm) - 合理范围（未训练的初始模型）
- PA-MPJPE: 0.1728 米 (172.8 mm) - 对齐后的误差更小（符合预期）

## 📊 影响和后续

### 影响
1. ✅ 现在可以在训练日志中看到真实的验证指标
2. ✅ TensorBoard可以显示MPJPE曲线，监控训练进度
3. ✅ `save_best='mpjpe'` 现在可以正常工作（保存最佳模型）

### 后续行动
1. ✅ 重启baseline训练（使用修复后的代码）
2. ✅ 备份旧训练目录 `work_dirs/bedlam_baseline_old_no_metrics/`（包含epoch 1-4但指标为0）
3. ✅ 更新实验记录文档 `BEDLAM_BASELINE_EXPERIMENT_LOG.md`

### 学习要点
1. **阅读参考实现**: `mocap_studio_dataset.py` 提供了正确的实现模板
2. **理解数据流**: 必须知道 `forward_test()` 返回什么格式
3. **检查字段名**: `'keypoints_pred'` vs `'preds'` - 字段名必须匹配
4. **类型转换**: 处理 `torch.Tensor` 和 `numpy` 之间的转换
5. **维度处理**: `visible` 可能是 (K,) 或 (K, 3)，需要统一

## 📝 相关代码位置

- **Dataset类**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`
  - `evaluate()`: Line 210-228
  - `_report_metric()`: Line 230-291

- **Model类**: `mmpose/models/egocentric/egocentric_3d_pose.py`
  - `forward_test()`: Line 134-151 (返回格式)

- **参考实现**: `mmpose/datasets/datasets/egocentric/mocap_studio_dataset.py`
  - `evaluate()`: Line 154-176
  - `_report_metric()`: Line 178-220

- **评估工具**: `mmpose/core/evaluation/top_down_eval.py`
  - `keypoint_mpjpe()`: MPJPE计算函数

## 🎯 总结

这个Bug修复让BEDLAM训练的验证指标从"完全不可见"变成"可以正常监控"，是训练流程中的关键修复。现在可以：
- 实时观察模型性能（MPJPE曲线）
- 自动保存最佳模型
- 比较不同训练配置的效果

**修复时间**: 约1小时（从发现问题到测试成功）  
**修复难度**: 中等（需要理解MMCV的EvalHook机制和数据流）
