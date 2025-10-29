# BEDLAM Dual View Loss权重配置指南

## Loss组成

Dual View模型的总loss由以下4个部分组成：

```python
total_loss = root_pose_loss + body_pose_loss + shape_loss + joints_3d_mpjpe_loss
```

### 1. SMPLX参数Loss（MSE Loss）

**Root Pose Loss (Global Orientation)**
- 预测值：`pred_root_pose` (B, 3)
- GT值：`gt_root_pose` (B, 3)
- 计算：`1.0 * MSE(pred_root_pose, gt_root_pose)`
- 权重：`1.0` (默认)

**Body Pose Loss**
- 预测值：`pred_body_pose` (B, 63) - 21个body joints × 3
- GT值：`gt_body_pose` (B, 63)
- 计算：`1.0 * MSE(pred_body_pose, gt_body_pose)`
- 权重：`1.0` (默认)

**Shape Loss (Betas)**
- 预测值：`pred_shape` (B, 10)
- GT值：`gt_shape` (B, 10)
- 计算：`0.1 * MSE(pred_shape, gt_shape)`
- 权重：`0.1` (默认，较小因为shape变化小)

### 2. 3D Joint MPJPE Loss

**MPJPE Loss**
- 流程：
  1. 使用SMPLX Forward Kinematics从预测的SMPLX参数计算3D joints (127个)
  2. 提取Mo2Cap2的15个body joints
  3. 与GT 3D joints计算MPJPE（Mean Per Joint Position Error）
- 预测值：`pred_joints_3d` (B, 15, 3) - 从SMPLX参数计算得到
- GT值：`gt_joints_3d` (B, 15, 3) - 数据集中的Mo2Cap2 joints
- 计算：`10.0 * MPJPE(pred_joints_3d, gt_joints_3d)`
- 权重：`10.0` (默认)
- 单位：毫米 (mm)

---

## 如何调整Loss权重

### 方法1：调整3D Joint Loss权重（推荐）

**位置**：配置文件中的 `model.smplx_head.joint_loss_weight`

**文件**：
- Debug版本：`configs/egofullbody/bedlam_dual_view_train_debug.py`
- 正式版本：`configs/egofullbody/bedlam_dual_view_train.py`

**修改示例**：

```python
model = dict(
    type='DualViewPose',
    ...
    smplx_head=dict(
        type='BodyRotationNet',
        ...
        joint_loss_weight=10.0,  # ⬅️ 在这里修改！
        # 调整建议：
        # - 5.0-10.0: 标准范围，平衡SMPLX参数和3D joint
        # - 15.0-20.0: 更强调3D joint准确性
        # - 1.0-5.0: 更强调SMPLX参数准确性
    ),
)
```

**推荐值**：
- `joint_loss_weight=10.0` - **默认推荐**，平衡SMPLX参数和3D joint
- `joint_loss_weight=5.0` - 如果训练不稳定，可以降低
- `joint_loss_weight=15.0` - 如果希望更好的3D joint准确性

### 方法2：调整SMPLX参数Loss权重（高级）

**位置**：`mmpose/models/heads/body_rotation_net.py` 的 `get_loss()` 方法

**代码位置**：

```python
def get_loss(self, output, target, target_weight=None, target_joints_3d=None):
    """Compute loss for body parameters."""
    losses = {}
    
    # Default weights if not provided
    if target_weight is None:
        target_weight = {
            'root_pose': 1.0,      # ⬅️ 修改这里调整root pose权重
            'body_pose': 1.0,      # ⬅️ 修改这里调整body pose权重
            'shape': 0.1,          # ⬅️ 修改这里调整shape权重
        }
    ...
```

**注意**：修改此处需要编辑源代码，不建议初学者使用。

---

## Loss权重选择指南

### 场景1：标准训练（推荐）

```python
joint_loss_weight=10.0  # 3D joint loss
# SMPLX参数使用默认权重：root_pose=1.0, body_pose=1.0, shape=0.1
```

**特点**：
- 平衡SMPLX参数和3D joint准确性
- 适合大多数场景
- 收敛稳定

### 场景2：强调3D Joint准确性

```python
joint_loss_weight=15.0 或 20.0
```

**使用场景**：
- 主要关注MPJPE指标
- 与baseline进行3D joint性能对比
- 希望更好的可视化效果

**风险**：
- 可能牺牲SMPLX参数的准确性
- 训练可能更不稳定（梯度较大）

### 场景3：强调SMPLX参数准确性

```python
joint_loss_weight=5.0 或更低
```

**使用场景**：
- 关注SMPLX重建质量
- 需要accurate的body shape和pose参数
- 用于下游任务（如mesh reconstruction）

**风险**：
- MPJPE可能不如高权重时好
- 与baseline对比时可能不占优势

### 场景4：训练不稳定时

```python
joint_loss_weight=5.0
# 或降低学习率：lr=5e-5
```

**症状**：
- Loss出现NaN
- Loss剧烈震荡
- 梯度爆炸

**解决方案**：
1. 降低`joint_loss_weight`到5.0
2. 同时降低学习率
3. 检查梯度裁剪：`optimizer_config=dict(grad_clip=dict(max_norm=1.0))`

---

## Loss权重的影响分析

### 数值范围

| Loss Component | 典型数值范围 | 单位 |
|---------------|-------------|------|
| root_pose_loss | 0.01-0.1 | - |
| body_pose_loss | 0.1-1.0 | - |
| shape_loss | 0.001-0.01 | - |
| mpjpe_loss (无权重) | 100-200 | mm |
| mpjpe_loss (×10) | 1000-2000 | mm |

### 权重平衡

**为什么shape_loss权重较小（0.1）？**
- Shape参数变化范围小（通常在-3到3之间）
- Shape对loss的贡献本身就小
- 避免shape loss淹没在其他loss中

**为什么joint_loss_weight较大（10.0）？**
- MPJPE的数值较大（100-200mm）
- 需要与MSE loss（通常0.1-1.0）保持平衡
- 确保3D joint约束有足够的影响力

### 实验建议

**阶段1：初始训练（Epoch 1-20）**
```python
joint_loss_weight=10.0  # 标准设置
```
观察loss曲线，确保稳定下降。

**阶段2：微调（Epoch 20-40）**
如果MPJPE不够好：
```python
joint_loss_weight=15.0  # 增加3D joint约束
```

**阶段3：最终优化（Epoch 40-60）**
根据验证集表现调整：
```python
joint_loss_weight=10.0-20.0  # 根据具体情况
```

---

## TensorBoard监控

在TensorBoard中查看各个loss component：

```bash
tensorboard --logdir work_dirs/bedlam_dual_view_train --port 6007
```

**关键曲线**：
- `train/root_pose_loss` - 应该稳定下降
- `train/body_pose_loss` - 应该稳定下降
- `train/shape_loss` - 数值较小，缓慢下降
- `train/mpjpe_loss` - **最重要**，应该持续下降
- `val/mpjpe` - **最重要**，验证集MPJPE
- `val/pa-mpjpe` - 验证集PA-MPJPE

**判断标准**：
- ✅ 好的训练：所有loss稳定下降，mpjpe_loss从1500→1000→800
- ⚠️ 需调整：某个loss不下降，或mpjpe_loss震荡
- ❌ 有问题：Loss出现NaN，或某个loss增长

---

## 常见问题

### Q1: Loss出现NaN怎么办？

**原因**：
- `joint_loss_weight`过大
- 学习率过高
- 梯度爆炸

**解决**：
```python
# 1. 降低joint_loss_weight
joint_loss_weight=5.0  # 从10.0降到5.0

# 2. 降低学习率
optimizer = dict(lr=5e-5)  # 从1e-4降到5e-5

# 3. 确保梯度裁剪
optimizer_config = dict(grad_clip=dict(max_norm=1.0))
```

### Q2: MPJPE不下降怎么办？

**可能原因**：
- `joint_loss_weight`过小
- 数据问题
- SMPLX FK计算失败

**解决**：
```python
# 1. 增加joint_loss_weight
joint_loss_weight=15.0  # 从10.0增加到15.0

# 2. 检查日志中是否有SMPLX FK失败的warning
# 3. 验证数据集中的3D joints是否正确
```

### Q3: 如何与Baseline对比？

**Baseline配置**（参考）：
- Loss: `MPJPELoss` only
- 直接预测3D joints（不经过SMPLX）

**Dual View配置**：
- Loss: SMPLX参数loss + MPJPE loss
- 通过SMPLX FK计算3D joints

**公平对比**：
- 主要看验证集的`val/mpjpe`和`val/pa-mpjpe`
- Dual View应该在Epoch 30-60后超越Baseline
- 如果不如Baseline，考虑增加`joint_loss_weight`

---

## 总结

**推荐配置（开始训练）**：
```python
model = dict(
    ...
    smplx_head=dict(
        ...
        joint_loss_weight=10.0,  # 标准推荐值
    ),
)
```

**监控要点**：
1. 所有loss都应该稳定下降
2. `train/mpjpe_loss`应该从1500降到800以下
3. `val/mpjpe`应该从200降到100以下
4. 如果不稳定，降低`joint_loss_weight`
5. 如果MPJPE不够好，增加`joint_loss_weight`

**调整原则**：
- 先用默认值（10.0）训练几个epoch
- 观察loss曲线和验证集表现
- 根据需要微调（5.0-20.0范围内）
- 记录每次调整的效果

---

**文档创建日期**：2025-10-21  
**版本**：v1.0
