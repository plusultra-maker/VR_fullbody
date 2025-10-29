# Wholebody Loss Bug Fix

## 问题描述
用户报告在训练过程中，TensorBoard 只显示 `mpjpe_loss_mo2cap2`，但没有显示 `mpjpe_loss_wholebody`，尽管：
- 配置文件中设置了 `loss_weight_joint_wholebody=1.0`
- CollectDual 的 `meta_keys` 包含了 `'wholebody_local_joints'`
- PKL 文件中确实存在 `wholebody_local_joints` 字段

## 根本原因

**问题位置**：`mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py` 的 `prepare_data()` 方法

在 `prepare_data()` 方法中，只添加了 `mo2cap2_local_joints` 到返回的 `result` 字典，但忘记添加 `wholebody_local_joints`：

```python
# 原代码（第181-183行）- 有问题
if 'mo2cap2_local_joints' in data:
    result['mo2cap2_local_joints'] = data['mo2cap2_local_joints']
```

这导致尽管 PKL 文件包含 `wholebody_local_joints`，但它没有被传递给 pipeline，最终 `img_metas` 中也就没有这个字段。

## 调试过程

1. **验证 PKL 文件**：确认 PKL 文件中确实包含 `wholebody_local_joints` (55, 3)
2. **添加调试打印**：在 `forward_train()` 和 `get_loss()` 中添加调试信息
3. **发现问题**：调试输出显示 `img_metas` 的 keys 只有 `['pov_image_file', 'third_image_file', 'mo2cap2_local_joints']`，缺少 `wholebody_local_joints`
4. **追踪数据流**：检查 dataset → prepare_data → pipeline → CollectDual → img_metas
5. **定位根因**：在 `prepare_data()` 中没有把 `wholebody_local_joints` 添加到 `result`

## 修复方案

**文件**：`mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`

**位置**：第181-185行

**修复代码**：
```python
# ⭐ ALWAYS include mo2cap2_local_joints AND wholebody_local_joints for 3D joint loss
if 'mo2cap2_local_joints' in data:
    result['mo2cap2_local_joints'] = data['mo2cap2_local_joints']
if 'wholebody_local_joints' in data:
    result['wholebody_local_joints'] = data['wholebody_local_joints']
```

## 验证

运行测试脚本 `test_wholebody_data_loading.py`：

```
✅ prepare_data() output keys: [..., 'mo2cap2_local_joints', 'wholebody_local_joints', ...]
✅ mo2cap2_local_joints shape: (15, 3)
✅ wholebody_local_joints shape: (55, 3)

After pipeline:
✅ mo2cap2_local_joints in img_metas: shape=(15, 3)
✅ wholebody_local_joints in img_metas: shape=(55, 3)
```

## 附加清理

同时移除了之前添加的调试打印语句：
- `mmpose/models/detectors/dual_view_pose.py` 中的 DEBUG 打印
- `mmpose/models/heads/body_rotation_net_v2.py` 中的 DEBUG 打印

保留了异常处理的改进（打印异常而不是静默捕获）。

## 后续修复：DataContainer 处理

### 问题
Validation 阶段出现警告：
```
TypeError: 'DataContainer' object is not iterable
[WARNING] Failed to extract target joints from img_metas: 'DataContainer' object is not iterable
```

### 原因
在 validation 模式下，`img_metas` 被 mmcv 包装成了 `DataContainer` 对象（用于 CPU-only 数据），不能直接迭代。而在 training 模式下，`img_metas` 是普通的 list。

### 修复
在 `mmpose/models/detectors/dual_view_pose.py` 的 `forward_train()` 中添加 DataContainer 处理：

```python
# 处理DataContainer包装的img_metas（validation时）
from mmcv.parallel import DataContainer
if isinstance(img_metas, DataContainer):
    img_metas = img_metas.data
```

这样无论是 training 还是 validation，都能正确提取 `img_metas` 中的数据。

## 影响范围

**修复的功能**：
- ✅ 训练时正确计算 `mpjpe_loss_wholebody`
- ✅ TensorBoard 中显示 wholebody loss 曲线
- ✅ 验证时计算 wholebody 评估指标（mpjpe_wholebody, pa_mpjpe_wholebody）

**不影响**：
- ✅ 现有的 mo2cap2 loss 计算
- ✅ 其他 SMPLX 参数 loss
- ✅ 数据加载性能

## 下一步

现在可以正常训练，TensorBoard 应该显示：

**Training losses**:
- `train/loss_root_pose`
- `train/loss_body_pose`
- `train/loss_shape`
- `train/loss_left_hand`
- `train/loss_right_hand`
- `train/mpjpe_loss_mo2cap2`
- `train/mpjpe_loss_wholebody` ✅ **现在会出现**

**Validation metrics**:
- `val/mpjpe_mo2cap2`
- `val/pa_mpjpe_mo2cap2`
- `val/mpjpe_wholebody` ✅ **现在会出现**
- `val/pa_mpjpe_wholebody` ✅ **现在会出现**

---

**修复日期**：2025-10-24  
**影响版本**：所有使用 BedlamDualViewDataset 的配置
