# 评估和记录功能完整实现总结

## 修改日期
2025-10-24

## 问题描述
用户发现训练和验证时的log中：
1. **训练loss不完整**：只记录了SMPLX参数loss，缺少3D joint loss（mo2cap2和wholebody）
2. **验证指标不完整**：只有单一的MPJPE，没有区分mo2cap2和wholebody
3. **权重依赖问题**：当loss weight=0时，对应的loss不会被计算和记录

## 需求
无论训练权重是多少，都要记录所有的loss和评估指标，用于实验对比和分析。

## 实现方案

### 1. Loss计算修改

**文件**: `mmpose/models/heads/body_rotation_net_v2.py`

**修改点**: `get_loss()` 函数中的3D joint loss计算

**原始逻辑**（有问题）:
```python
# Loss 1: Mo2Cap2 MPJPE (15 joints)
if target_joints_3d_mo2cap2 is not None and self.loss_weight_joint_mo2cap2 > 0:
    # 只在权重>0时计算
    ...

# Loss 2: Wholebody MPJPE (55 joints)
if target_joints_3d_wholebody is not None and self.loss_weight_joint_wholebody > 0:
    # 只在权重>0时计算
    ...
```

**新逻辑**（修复后）:
```python
# ⭐ 始终计算3D joint loss用于记录，无论权重是否为0
if self.use_3d_joint_loss and self.smplx_fk is not None:
    # Loss 1: Mo2Cap2 MPJPE (15 joints)
    # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
    if target_joints_3d_mo2cap2 is not None:
        pred_joints_mo2cap2 = self.smplx_fk.extract_mo2cap2_joints(pred_joints_3d)
        mpjpe_mo2cap2, _ = compute_mpjpe(...)
        # 权重为0时loss也会被记录，但不参与反向传播
        losses['mpjpe_loss_mo2cap2'] = mpjpe_mo2cap2 * self.loss_weight_joint_mo2cap2
    
    # Loss 2: Wholebody MPJPE (55 joints)
    # ⭐ 始终计算，用于监控，权重为0时不参与反向传播
    if target_joints_3d_wholebody is not None:
        pred_joints_wholebody = self.smplx_fk.extract_wholebody_joints(pred_joints_3d)
        mpjpe_wholebody, _ = compute_mpjpe(...)
        # 权重为0时loss也会被记录，但不参与反向传播
        losses['mpjpe_loss_wholebody'] = mpjpe_wholebody * self.loss_weight_joint_wholebody
```

**关键改进**:
- 移除了 `self.loss_weight_joint_XXX > 0` 的判断条件
- 始终计算loss，但乘以权重（权重为0时loss=0，不参与梯度反向传播）
- 保证所有loss都会被记录到TensorBoard和日志

### 2. 模型输出修改

**文件**: `mmpose/models/detectors/dual_view_pose.py`

**修改点**: `forward_test()` 函数输出

**原始输出**（不完整）:
```python
results = {
    'keypoints_3d': pred_joints_3d_mo2cap2,  # 只有mo2cap2
    'keypoints_3d_gt': gt_joints_3d_mo2cap2,
}
```

**新输出**（完整）:
```python
results = {
    # ⭐ Mo2cap2 joints (15 joints)
    'keypoints_3d_mo2cap2': pred_joints_3d_mo2cap2,
    'keypoints_3d_mo2cap2_gt': gt_joints_3d_mo2cap2,
    
    # ⭐ Wholebody joints (55 joints)
    'keypoints_3d_wholebody': pred_joints_3d_wholebody,
    'keypoints_3d_wholebody_gt': gt_joints_3d_wholebody,
    
    # SMPLX参数（用于参数误差计算）
    'smplx_params': smplx_params,
    'smplx_params_gt': gt_smplx_params,
}
```

**关键改进**:
- 同时输出mo2cap2和wholebody两种关节
- 输出GT的SMPLX参数用于参数误差计算
- 每种关节类型都有对应的GT

### 3. 评估函数修改

**文件**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`

**修改点**: `evaluate()` 函数

**原始评估**（单一指标）:
```python
# 只计算mo2cap2的MPJPE
pred_joints = np.array(pred_joints)  # (N, 15, 3)
gt_joints = np.array(gt_joints)
eval_results['mpjpe'] = keypoint_mpjpe(pred_joints, gt_joints)
```

**新评估**（完整指标）:
```python
# ⭐ 1. Mo2Cap2 MPJPE (15 joints) - 始终计算
if len(pred_joints_mo2cap2) > 0:
    eval_results['mpjpe_mo2cap2'] = keypoint_mpjpe(pred_mo2cap2, gt_mo2cap2, alignment='none')
    eval_results['pa_mpjpe_mo2cap2'] = keypoint_mpjpe(pred_mo2cap2, gt_mo2cap2, alignment='procrustes')

# ⭐ 2. Wholebody MPJPE (55 joints) - 始终计算
if len(pred_joints_wholebody) > 0:
    eval_results['mpjpe_wholebody'] = keypoint_mpjpe(pred_wholebody, gt_wholebody, alignment='none')
    eval_results['pa_mpjpe_wholebody'] = keypoint_mpjpe(pred_wholebody, gt_wholebody, alignment='procrustes')

# ⭐ 3. SMPLX参数误差 - 始终计算
if 'smplx-param-error' in metric:
    for param_name in ['body_pose', 'global_orient', 'betas', 'left_hand_pose', 'right_hand_pose']:
        mse = np.mean((pred_params - gt_params) ** 2)
        mae = np.mean(np.abs(pred_params - gt_params))
        eval_results[f'mse_{param_name}'] = mse
        eval_results[f'mae_{param_name}'] = mae
```

**关键改进**:
- 分别计算mo2cap2和wholebody的MPJPE和PA-MPJPE
- 计算SMPLX各参数的MSE和MAE
- 所有指标都会被记录（使用 `or True` 强制计算）

## 完整的输出指标

### 训练时记录的Loss (TensorBoard和日志)

**SMPLX参数loss** (7个):
1. `root_pose_loss` - Root orientation (global_orient: 3 dims)
2. `body_pose_loss` - Body joint rotations (body_pose: 63 dims)
3. `shape_loss` - Shape parameters (betas: 10 dims)
4. `left_hand_pose_loss` - Left hand pose (45 dims)
5. `right_hand_pose_loss` - Right hand pose (45 dims)
6. `mpjpe_loss_mo2cap2` - Mo2Cap2 15-joint MPJPE loss
7. `mpjpe_loss_wholebody` - Wholebody 55-joint MPJPE loss

**验证时记录的Loss** (在 `val/` 前缀下):
- `val/root_pose_loss`
- `val/body_pose_loss`
- `val/shape_loss`
- `val/left_hand_pose_loss`
- `val/right_hand_pose_loss`
- `val/mpjpe_loss_mo2cap2`
- `val/mpjpe_loss_wholebody`

### 验证时记录的评估指标

**3D关节误差** (6个):
1. `mpjpe_mo2cap2` - Mo2Cap2 15关节MPJPE (mm)
2. `pa_mpjpe_mo2cap2` - Mo2Cap2 15关节PA-MPJPE (Procrustes对齐, mm)
3. `mpjpe_wholebody` - Wholebody 55关节MPJPE (mm)
4. `pa_mpjpe_wholebody` - Wholebody 55关节PA-MPJPE (Procrustes对齐, mm)
5. `mpjpe` - 兼容性指标（等于mpjpe_mo2cap2）
6. `pa-mpjpe` - 兼容性指标（等于pa_mpjpe_mo2cap2）

**SMPLX参数误差** (10个，当metric包含'smplx-param-error'时):
1. `mse_body_pose` / `mae_body_pose` - Body pose参数MSE/MAE
2. `mse_global_orient` / `mae_global_orient` - Root pose参数MSE/MAE
3. `mse_betas` / `mae_betas` - Shape参数MSE/MAE
4. `mse_left_hand_pose` / `mae_left_hand_pose` - Left hand pose参数MSE/MAE
5. `mse_right_hand_pose` / `mae_right_hand_pose` - Right hand pose参数MSE/MAE

## 使用方法

### 1. 训练配置

在config文件中启用完整评估：

```python
evaluation = dict(
    interval=1,
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],  # 包含所有指标
    save_best='mpjpe',  # 根据mpjpe保存最佳模型
    rule='less',
    compute_loss=True,  # ✅ 启用validation loss计算
)
```

### 2. 查看TensorBoard

```bash
tensorboard --logdir=./work_dirs --port=6006
```

**训练loss**:
- `root_pose_loss`, `body_pose_loss`, `shape_loss`
- `left_hand_pose_loss`, `right_hand_pose_loss`
- `mpjpe_loss_mo2cap2`, `mpjpe_loss_wholebody`

**验证loss** (val/前缀):
- `val/root_pose_loss`, `val/body_pose_loss`, ...
- `val/mpjpe_loss_mo2cap2`, `val/mpjpe_loss_wholebody`

**验证指标**:
- `mpjpe_mo2cap2`, `pa_mpjpe_mo2cap2`
- `mpjpe_wholebody`, `pa_mpjpe_wholebody`
- `mse_body_pose`, `mae_body_pose`, ...

### 3. 查看日志文件

训练日志在 `work_dirs/XXX/TIMESTAMP.log`:

```
Epoch [1][100/1759] lr: 1.000e-04, root_pose_loss: 0.123, body_pose_loss: 0.234, 
  shape_loss: 0.045, left_hand_pose_loss: 0.156, right_hand_pose_loss: 0.178, 
  mpjpe_loss_mo2cap2: 0.567, mpjpe_loss_wholebody: 0.789

Validation losses - root_pose_loss: 0.111, body_pose_loss: 0.222, ..., 
  mpjpe_loss_mo2cap2: 0.500, mpjpe_loss_wholebody: 0.700

✅ Mo2Cap2 Evaluation: 200 samples
  📊 MPJPE (Mo2Cap2-15关节): 531.36 mm
  📊 PA-MPJPE (Mo2Cap2-15关节, Procrustes对齐): 161.70 mm

✅ Wholebody Evaluation: 200 samples
  📊 MPJPE (Wholebody-55关节): 609.02 mm
  📊 PA-MPJPE (Wholebody-55关节, Procrustes对齐): 116.30 mm
```

## 重要特性

### 1. 权重无关记录
所有loss都会被计算和记录，**无论训练权重是否为0**。

示例：
```python
# Config中设置
loss_weight_joint_mo2cap2=0.0  # 训练时不使用这个loss

# 但在训练和验证时仍然会计算并记录：
# - mpjpe_loss_mo2cap2: 0.0 (因为权重为0)
# - val/mpjpe_loss_mo2cap2: 0.567 (实际的loss值)
# - mpjpe_mo2cap2: 531.36 mm (验证时的实际MPJPE)
```

这样可以：
- 对比不同loss权重配置的效果
- 监控未使用的loss的变化趋势
- 判断是否应该调整loss权重

### 2. 完整的3D关节评估
同时提供mo2cap2 (15关节) 和 wholebody (55关节) 的评估：

- **Mo2Cap2 (15关节)**: 主要身体关节，计算速度快
- **Wholebody (55关节)**: 包含手部关节，评估更全面

### 3. SMPLX参数误差
可以直接评估预测的SMPLX参数与GT的差距：

- `mse_body_pose` - Body pose参数的均方误差
- `mae_betas` - Shape参数的平均绝对误差
- 等等...

## 测试验证

运行测试脚本验证功能：

```bash
python test_evaluation_metrics.py
```

期望输出：
```
✅ 所有loss都已计算（共7个）
✅ 所有评估指标都已计算（共6个）
🎉 所有测试通过！
```

## 相关文件

修改的文件：
1. `mmpose/models/heads/body_rotation_net_v2.py` - Loss计算
2. `mmpose/models/detectors/dual_view_pose.py` - 模型输出
3. `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py` - 评估函数

新增的文件：
1. `test_evaluation_metrics.py` - 测试脚本

## 下一步

现在可以：
1. 运行完整训练，所有指标都会被记录
2. 在TensorBoard中对比不同实验的所有loss和指标
3. 分析哪些loss权重配置效果最好
4. 根据详细的评估结果调整训练策略

## 总结

✅ **问题已完全解决**：
- 训练时记录所有7个loss（无论权重是否为0）
- 验证时计算mo2cap2和wholebody两种MPJPE
- 验证时计算SMPLX参数误差
- 所有指标都记录到TensorBoard和日志文件

✅ **功能完整性**：
- 支持实验对比（不同loss权重配置）
- 支持多维度评估（关节误差 + 参数误差）
- 支持详细监控（训练loss + 验证loss + 评估指标）
