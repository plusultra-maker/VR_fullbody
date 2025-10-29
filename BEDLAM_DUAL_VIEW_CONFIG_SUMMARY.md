# BEDLAM Dual View 配置完成总结

## ✅ 已完成的工作

### 1. Debug配置文件
创建了 `configs/egofullbody/bedlam_dual_view_train_debug.py`
- 使用小数据集（val.pkl）快速测试
- batch_size=2, epochs=2
- 完整的TensorBoard和日志配置

### 2. 正式训练配置
更新了 `configs/egofullbody/bedlam_dual_view_train.py`
- 添加TensorBoard日志（每50 iterations）
- 每1 epoch评估和保存checkpoint
- Loss权重配置说明

### 3. 训练启动脚本
- `scripts/run_bedlam_dual_training.sh` - 正式训练脚本（使用tmux）
- `scripts/test_bedlam_dual_debug.sh` - Debug测试脚本

### 4. 文档
- `BEDLAM_DUAL_VIEW_EXPERIMENT_LOG.md` - 实验记录模板
- `BEDLAM_DUAL_VIEW_QUICKSTART.md` - 快速启动指南
- `docs/LOSS_WEIGHT_CONFIGURATION_GUIDE.md` - Loss权重配置详细指南

---

## 📊 Loss权重配置位置

### 主要权重：`joint_loss_weight`

**位置**：配置文件中的 `model.smplx_head.joint_loss_weight`

```python
model = dict(
    ...
    smplx_head=dict(
        type='BodyRotationNet',
        ...
        joint_loss_weight=10.0,  # ⬅️ 在这里调整3D joint loss权重
    ),
)
```

**推荐值**：
- `10.0` - 默认推荐，平衡SMPLX参数和3D joint
- `5.0` - 如果训练不稳定
- `15.0-20.0` - 如果希望更好的3D joint准确性

### SMPLX参数权重（高级）

**位置**：`mmpose/models/heads/body_rotation_net.py` 的 `get_loss()` 方法

```python
def get_loss(self, output, target, target_weight=None, target_joints_3d=None):
    if target_weight is None:
        target_weight = {
            'root_pose': 1.0,    # ⬅️ Global orient权重
            'body_pose': 1.0,    # ⬅️ Body pose权重
            'shape': 0.1,        # ⬅️ Shape权重（较小）
        }
```

---

## 🚨 当前问题

### RecursionError in DataLoader

**错误**：
```
RecursionError: maximum recursion depth exceeded
File "mmcv/parallel/collate.py", line 77, in collate
```

**原因**：
`BedlamDualViewDataset` 的 `__getitem__` 方法返回的数据结构有问题，导致 mmcv 的 collate 函数进入无限递归。

**可能的问题**：
1. Dataset返回的数据包含嵌套过深的列表/元组
2. Dataset返回的某个字段包含了自己的引用（循环引用）
3. CollectDual transform处理数据时产生了问题

---

## 🔧 下一步需要做的

### 1. 检查和修复BedlamDualViewDataset

需要检查：
- `mmpose/datasets/bedlam_dual_view_dataset.py` 是否存在
- `__getitem__` 方法返回的数据结构
- `CollectDual` transform的实现

### 2. 测试数据加载

创建一个简单的测试脚本：
```python
from mmpose.datasets import build_dataset
from mmcv import Config

cfg = Config.fromfile('configs/egofullbody/bedlam_dual_view_train_debug.py')
dataset = build_dataset(cfg.data.train)
sample = dataset[0]
print(type(sample))
print(sample.keys())
```

### 3. 修复后再测试

一旦数据加载问题解决，就可以：
1. 运行debug训练测试
2. 验证evaluation是否正常
3. 运行正式训练

---

## 📝 训练配置总结

### Debug版本
```bash
bash scripts/test_bedlam_dual_debug.sh 5
```
- 数据：val.pkl (test_mode=True限制样本数)
- Epochs: 2
- Batch: 2
- 预计时间：2-10分钟

### 正式版本
```bash
bash scripts/run_bedlam_dual_training.sh 5
```
- 数据：train.pkl (完整训练集)
- Epochs: 60
- Batch: 1
- 预计时间：待定（取决于样本数）

---

## 💡 重要提示

### Loss权重说明

**总Loss公式**：
```
total_loss = 1.0 * MSE(pred_root_pose, gt_root_pose)
           + 1.0 * MSE(pred_body_pose, gt_body_pose)
           + 0.1 * MSE(pred_shape, gt_shape)
           + 10.0 * MPJPE(pred_joints_3d, gt_joints_3d)
```

**调整原则**：
1. 先用默认值 `joint_loss_weight=10.0` 训练
2. 观察TensorBoard中的各个loss曲线
3. 如果MPJPE不下降，增加 `joint_loss_weight` 到15.0-20.0
4. 如果训练不稳定（Loss震荡或NaN），降低到5.0

### 监控要点

在TensorBoard中关注：
- `train/root_pose_loss` - 应稳定下降
- `train/body_pose_loss` - 应稳定下降
- `train/shape_loss` - 数值较小，缓慢下降
- `train/mpjpe_loss` - **最重要**，应从1500→1000→800
- `val/mpjpe` - **最重要**，验证集MPJPE，应从200→150→100
- `val/pa-mpjpe` - 验证集PA-MPJPE

---

## 📚 参考文档

详细信息请查看：
1. **Loss权重配置**：`docs/LOSS_WEIGHT_CONFIGURATION_GUIDE.md`
2. **实验记录模板**：`BEDLAM_DUAL_VIEW_EXPERIMENT_LOG.md`
3. **快速启动**：`BEDLAM_DUAL_VIEW_QUICKSTART.md`
4. **实现细节**：`docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_DETAILS.md`

---

**日期**：2025-10-21  
**状态**：配置完成，等待数据加载问题修复
