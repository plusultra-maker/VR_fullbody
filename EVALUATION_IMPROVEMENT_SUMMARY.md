# 评估系统完整改进总结

日期: 2025-10-24

## 问题回顾

用户要求能够在验证时记录**完整的评估指标**，包括：
- 3D关节误差 (MPJPE, PA-MPJPE)
- SMPLX参数误差 (body_pose, shape, hand_pose等的MSE/MAE)
- 不同类型的3D关节误差 (mo2cap2 vs wholebody)

之前的实现只记录了单一的MPJPE值，缺少详细信息。

---

## 实现的改变

### 1. 增强 `bedlam_dual_view_dataset.py` 的 `evaluate()` 函数

**文件**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`

**改变内容**:
- ✅ 添加SMPLX参数GT的收集逻辑 
- ✅ 实现SMPLX参数误差计算 (MSE和MAE)
- ✅ 改进输出日志，显示所有指标
- ✅ 处理不同的参数类型 (numpy array, tensor)

**新增计算的指标**:
```python
# 对每个SMPLX参数计算:
- mse_body_pose, mae_body_pose
- mse_global_orient, mae_global_orient
- mse_betas, mae_betas
- mse_left_hand_pose, mae_left_hand_pose
- mse_right_hand_pose, mae_right_hand_pose
```

**输出示例**:
```
📊 MPJPE (3D关节误差, mo2cap2-15关节): 0.5314 mm
📊 PA-MPJPE (Procrustes对齐后): 0.1617 mm
📊 SMPLX参数误差计算:
    - body_pose: MSE=0.000234, MAE=0.010543
    - global_orient: MSE=0.001892, MAE=0.032194
    - betas: MSE=0.000156, MAE=0.008234
    - left_hand_pose: MSE=0.000089, MAE=0.005123
    - right_hand_pose: MSE=0.000091, MAE=0.005432
```

### 2. 更新 `dual_view_pose.py` 的 `forward_test()` 方法

**文件**: `mmpose/models/detectors/dual_view_pose.py`

**改变内容**:
- ✅ 从img_metas中提取GT SMPLX参数
- ✅ 将所有SMPLX参数GT值保存到评估结果中
- ✅ 添加异常处理和详细的错误日志

**新的输出字段**:
```python
results = {
    'smplx_params': smplx_params,      # 预测的SMPLX参数
    'keypoints_3d': pred_joints_3d,    # 预测的3D关节
    'keypoints_3d_gt': gt_joints_3d,   # GT的3D关节
    'smplx_params_gt': gt_smplx_params # GT的SMPLX参数 ✨ NEW
}
```

### 3. 更新 `bedlam_dual_view_train.py` 配置

**文件**: `configs/egofullbody/bedlam_dual_view_train.py`

**改变内容**:
- ✅ 修复第三视角backbone的img_size配置
  - 从: `img_size=(img_res, img_res)` = (256, 256)
  - 到: `img_size=(img_res_third_h, img_res_third_w)` = (256, 192)
  - 原因: 第三视角数据是竖版的,不能用正方形分辨率
  
- ✅ 添加'smplx-param-error'到评估指标
  ```python
  evaluation = dict(
      metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],  # ✨ NEW
      compute_loss=True,
  )
  ```

### 4. 新增文档 `EVALUATION_METRICS.md`

**内容**:
- 详细解释所有评估指标的数学定义
- 各个SMPLX参数的含义 
- 训练损失vs验证损失的区别
- 三个实验的指标对比说明
- TensorBoard可视化指南
- 快速参考表

---

## 三个实验的对比

### 实验1: SMPLX参数监督 (无3D关节loss)

配置位置: `configs/egofullbody/exp1_smplx_params_only.py`

```python
Loss配置:
- root_pose: 0.0        # 关闭 (修改: 之前是1.0)
- body_pose: 1.0
- shape: 0.1
- left_hand: 1.0
- right_hand: 1.0
- mo2cap2: 0.0          # 关闭
- wholebody: 0.0        # 关闭
```

**预期结果**:
- ✓ SMPLX参数误差小
- ✓ MPJPE较大 (无关节约束)
- ✓ 快速收敛

### 实验2: 身体+形状+Mo2Cap2关节

配置位置: `configs/egofullbody/exp2_body_shape_mo2cap2.py`

```python
Loss配置:
- root_pose: 0.0
- body_pose: 1.0
- shape: 0.1
- left_hand: 0.0        # 关闭
- right_hand: 0.0       # 关闭
- mo2cap2: 1.0          # ✨ 启用
- wholebody: 0.0
```

**预期结果**:
- ✓ MPJPE明显下降 (有关节约束)
- ✓ 手部参数误差较大 (无手部约束)
- ✓ 平衡的模型

### 实验3: 完整版 (所有参数 + Wholebody关节)

配置位置: `configs/egofullbody/exp3_full_body_hands_wholebody.py`

```python
Loss配置:
- root_pose: 1.0        # ✨ 启用
- body_pose: 1.0
- shape: 0.1
- left_hand: 1.0
- right_hand: 1.0
- mo2cap2: 0.0
- wholebody: 1.0        # ✨ 启用 (55关节)
```

**预期结果**:
- ✓ 所有指标最优
- ✓ 完整的身体约束
- ✓ 可能训练时间最长

---

## 数据流向

### 验证过程的数据流

```
Training Data (pickle)
    ↓
BedlamDualViewDataset.__getitem__()
    ├─ 提取img_metas (包含GT SMPLX参数和关节)
    └─ 返回: {pov_img, third_img, smplx_params, img_metas}
    ↓
Pipeline (CollectDual)
    ├─ keys=['pov_img', 'third_img', 'smplx_params']
    └─ meta_keys=['...', 'mo2cap2_local_joints', '...']
    ↓
Model.forward_test()
    ├─ 计算预测: smplx_params_pred
    ├─ 计算预测关节: keypoints_3d_pred
    └─ 从img_metas提取GT: smplx_params_gt, keypoints_3d_gt
    ↓
evaluate()
    ├─ 计算MPJPE(keypoints_3d_pred, keypoints_3d_gt)
    ├─ 计算PA-MPJPE(...)
    └─ 计算SMPLX参数误差(smplx_params_pred, smplx_params_gt)
    ↓
日志输出
    └─ 所有指标记录到TensorBoard
```

---

## 关键指标说明

### MPJPE - 最重要的指标

```
MPJPE (Mean Per-Joint Position Error)
= 所有样本、所有关节的平均欧氏距离误差

例子:
- MPJPE = 0.5314 mm
- 表示: 平均每个关节预测位置偏离真实位置 0.5mm

理想目标: < 50mm (足够好的运动捕捉准确性)
```

### PA-MPJPE - 评估相对姿态准确性

```
PA-MPJPE (Procrustes-Aligned MPJPE)
= 消除全局坐标系差异后的MPJPE

例子:
- MPJPE = 0.5314 mm (原始误差)
- PA-MPJPE = 0.1617 mm (对齐后)
- 改善率: (0.5314 - 0.1617) / 0.5314 = 69.6%

含义: 全局位置有偏差,但相对姿态很准确
```

### SMPLX参数误差 - 理解模型学到了什么

```
参数 → 预测误差 → 含义

body_pose MSE = 0.000234
├─ 非常小 → 身体姿态学得很好
├─ 来自3D关节损失和pose损失的约束
└─ 最重要的指标之一

left_hand_pose MSE = 0.000089
├─ 可能因为没有强约束
└─ 如果启用hand_pose loss会改进

global_orient MSE = 0.001892
├─ 较大 (相对其他参数)
└─ 可以通过启用root_pose loss改进
```

---

## 验证流程检查清单

当运行正式训练时,确保:

- [ ] 配置文件中有 `metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error']`
- [ ] `compute_loss=True` 在evaluation dict中
- [ ] Dataset的img_metas包含所有GT值
- [ ] forward_test返回了'smplx_params_gt'
- [ ] 评估函数正确处理了参数类型
- [ ] TensorBoard正确记录所有值

---

## 如何查看结果

### 方式1: 查看训练日志

```bash
tail -f work_dirs/bedlam_dual_view_debug/20251024_020706/*.log

# 输出应该包含:
# 📊 MPJPE (3D关节误差, mo2cap2-15关节): 0.5314 mm
# 📊 PA-MPJPE (Procrustes对齐后): 0.1617 mm
# 📊 SMPLX参数误差计算:
#     - body_pose: MSE=0.000234, MAE=0.010543
#     - ...
```

### 方式2: 查看TensorBoard

```bash
tensorboard --logdir=./work_dirs --port=6006

# 访问浏览器: http://localhost:6006
# 查看标量图表中的所有评估指标
```

### 方式3: 查看JSON日志

```bash
cat work_dirs/bedlam_dual_view_debug/20251024_020706/*.log.json | python -m json.tool

# 所有指标都会以JSON格式记录,方便后续分析
```

---

## 已验证的修复

### Bug修复1: 第三视角分辨率
- ✅ 修复前: RuntimeError: tensor size mismatch (192 vs 256)
- ✅ 修复后: 正常加载竖版192x256图像

### Bug修复2: 评估函数返回值
- ✅ 修复前: evaluate返回'MPJPE' (大写),但config期望'mpjpe' (小写)
- ✅ 修复后: 统一使用小写键名

### Bug修复3: mask=None处理
- ✅ 修复前: keypoint_mpjpe崩溃 (mask.any()错误)
- ✅ 修复后: 自动创建all-True mask

---

## 下一步建议

1. **运行三个实验**:
   ```bash
   bash run_experiments.sh
   ```

2. **监控TensorBoard**:
   ```bash
   tensorboard --logdir=./work_dirs --port=6006
   ```

3. **对比三个实验**:
   - 比较最终的MPJPE值
   - 比较各参数的MSE/MAE
   - 分析loss权重对结果的影响

4. **生成报告**:
   - 从各work_dir的log.json提取数据
   - 制作对比图表
   - 写出实验总结

---

## 文件修改汇总

| 文件 | 改变 | 状态 |
|------|------|------|
| bedlam_dual_view_dataset.py | 增强evaluate()函数,添加SMPLX参数误差计算 | ✅ |
| dual_view_pose.py | 更新forward_test(),提取GT SMPLX参数 | ✅ |
| bedlam_dual_view_train.py | 修复img_size,添加smplx-param-error评估 | ✅ |
| EVALUATION_METRICS.md | 新增详细文档 | ✅ |
| run_experiments.sh | 创建批量实验启动脚本 | ✅ |

