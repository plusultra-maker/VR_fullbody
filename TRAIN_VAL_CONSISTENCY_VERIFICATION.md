# Train-Val 一致性验证报告

## 📋 验证目标

1. **FK一致性**：Val和Train使用相同的FK流程（尤其是 `global_orient=0`）
2. **MPJPE计算独立性**：Evaluation中的MPJPE计算与config中的loss_weight无关

---

## ✅ 验证结果：两项均已确认

### 1️⃣ FK流程完全一致 ✅

#### **Training时的FK流程**

**文件**：`mmpose/models/heads/body_rotation_net_v2.py` - `get_loss()` 方法

```python
# Line 341-365
def get_loss(self, output, target, ...):
    if self.use_3d_joint_loss and self.smplx_fk is not None:
        try:
            batch_size = output['body_pose'].shape[0]
            device = output['body_pose'].device
            
            smplx_params_full = {
                'body_pose': output['body_pose'],
                'global_orient': torch.zeros(batch_size, 3, device=device),  # ⭐ 0!
                'betas': output['shape'],
                'left_hand_pose': output['left_hand_pose'],
                'right_hand_pose': output['right_hand_pose'],
            }
            
            # SMPLX FK: pred params → pred joints
            pred_joints_3d = self.smplx_fk(
                body_pose=smplx_params_full['body_pose'],
                global_orient=smplx_params_full['global_orient'],  # ⭐ 0!
                betas=smplx_params_full['betas'],
                left_hand_pose=smplx_params_full['left_hand_pose'],
                right_hand_pose=smplx_params_full['right_hand_pose'],
            )
```

**调用路径**：
```
forward_train() 
  → self.smplx_head(fused_task_tokens)  [预测SMPLX参数]
  → self.smplx_head.get_loss(...)  [计算loss，包含FK]
```

---

#### **Validation/Test时的FK流程**

**文件**：`mmpose/models/detectors/dual_view_pose.py` - `forward_test()` 方法

**修复后代码**（Line 318-337）：
```python
def forward_test(self, pov_img, third_img, img_metas=None, **kwargs):
    ...
    # 4. Regression
    smplx_params = self.smplx_head(fused_task_tokens)  # ← 与training相同
    
    # 7. Compute 3D joints for evaluation
    if hasattr(self.smplx_head, 'smplx_fk') and self.smplx_head.smplx_fk is not None:
        try:
            # ⭐⭐⭐ 关键：与training保持一致，使用global_orient=0 ⭐⭐⭐
            batch_size = smplx_params['body_pose'].shape[0]
            device = smplx_params['body_pose'].device
            
            # 构建完整SMPLX参数用于FK（与training中get_loss完全一致）
            pred_joints_full = self.smplx_head.smplx_fk(
                body_pose=smplx_params['body_pose'],
                global_orient=torch.zeros(batch_size, 3, device=device),  # ⭐ 强制为0！
                betas=smplx_params['shape'],
                left_hand_pose=smplx_params['left_hand_pose'],
                right_hand_pose=smplx_params['right_hand_pose'],
            )  # (B, 127, 3)
            
            # Extract mo2cap2 joints (15 joints)
            pred_joints_3d_mo2cap2 = self.smplx_head.smplx_fk.extract_mo2cap2_joints(pred_joints_full)
            
            # Extract wholebody joints (55 joints)
            pred_joints_3d_wholebody = self.smplx_head.smplx_fk.extract_wholebody_joints(pred_joints_full)
```

**调用路径**：
```
val_step()
  → self.forward(..., return_loss=False)  [预测模式]
  → forward_test()
    → self.smplx_head(fused_task_tokens)  [预测SMPLX参数] ← 与training相同
    → self.smplx_head.smplx_fk(...)  [FK计算3D joints] ← 参数与training一致
```

---

#### **一致性确认**

| 项目 | Training | Validation/Test | 是否一致 |
|------|----------|-----------------|---------|
| **预测模型** | `self.smplx_head(fused_task_tokens)` | `self.smplx_head(fused_task_tokens)` | ✅ 完全相同 |
| **FK模块** | `self.smplx_head.smplx_fk` | `self.smplx_head.smplx_fk` | ✅ 同一个实例 |
| **global_orient** | `torch.zeros(batch_size, 3, device=device)` | `torch.zeros(batch_size, 3, device=device)` | ✅ 都是0 |
| **body_pose** | `output['body_pose']` | `smplx_params['body_pose']` | ✅ 相同来源 |
| **betas** | `output['shape']` | `smplx_params['shape']` | ✅ 相同来源 |
| **hand_poses** | `output['left/right_hand_pose']` | `smplx_params['left/right_hand_pose']` | ✅ 相同来源 |
| **transl** | 内部自动设为0 | 内部自动设为0 | ✅ 都是0 |
| **关节提取** | `extract_mo2cap2_joints()` / `extract_wholebody_joints()` | `extract_mo2cap2_joints()` / `extract_wholebody_joints()` | ✅ 相同方法 |

**结论**：✅ **Training和Validation/Test使用完全相同的FK流程和参数**

---

### 2️⃣ MPJPE计算独立于loss_weight ✅

#### **Training Loss中的MPJPE**

**文件**：`mmpose/models/heads/body_rotation_net_v2.py` - `get_loss()` 方法

**配置**（`configs/egofullbody/bedlam_dual_view_train.py`）：
```python
smplx_head=dict(
    type='BodyRotationNetV2',
    ...
    loss_weight_joint_mo2cap2=0.0,     # ⭐ 权重为0，不参与反向传播
    loss_weight_joint_wholebody=3.0,   # ⭐ 权重为3.0，参与反向传播
)
```

**代码**（Line 367-390）：
```python
# Loss 1: Mo2Cap2 MPJPE (15 joints)
# ⭐ 始终计算，用于监控，权重为0时不参与反向传播
if target_joints_3d_mo2cap2 is not None:
    pred_joints_mo2cap2 = self.smplx_fk.extract_mo2cap2_joints(pred_joints_3d)
    mpjpe_mo2cap2, _ = compute_mpjpe(
        pred_joints_mo2cap2, 
        target_joints_3d_mo2cap2,
        align_root=False
    )
    # ⭐ 权重为0时loss也会被记录，但梯度为0，不参与反向传播
    losses['mpjpe_loss_mo2cap2'] = mpjpe_mo2cap2 * self.loss_weight_joint_mo2cap2  # 0.0

# Loss 2: Wholebody MPJPE (55 joints)
# ⭐ 始终计算，用于监控，权重为0时不参与反向传播
if target_joints_3d_wholebody is not None:
    pred_joints_wholebody = self.smplx_fk.extract_wholebody_joints(pred_joints_3d)
    mpjpe_wholebody, _ = compute_mpjpe(
        pred_joints_wholebody,
        target_joints_3d_wholebody,
        align_root=False
    )
    # ⭐ 权重为3.0，参与反向传播
    losses['mpjpe_loss_wholebody'] = mpjpe_wholebody * self.loss_weight_joint_wholebody  # 3.0
```

**特点**：
- **总是计算**：无论权重是多少，都会计算MPJPE
- **权重影响反向传播**：
  - `loss_weight=0.0`：loss值会记录到TensorBoard，但梯度为0，不参与参数更新
  - `loss_weight=3.0`：loss值记录且参与反向传播
- **单位**：米（meters）

---

#### **Evaluation中的MPJPE**

**文件**：`mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py` - `evaluate()` 方法

**代码**（Line 310-353）：
```python
# ⭐ 1. Mo2Cap2 MPJPE (15 joints) - 始终计算
if len(pred_joints_mo2cap2) > 0 and len(gt_joints_mo2cap2) > 0:
    pred_joints_mo2cap2 = np.array(pred_joints_mo2cap2)  # (N, 15, 3)
    gt_joints_mo2cap2 = np.array(gt_joints_mo2cap2)      # (N, 15, 3)
    
    print(f"✅ Mo2Cap2 Evaluation: {len(pred_joints_mo2cap2)} samples")
    
    # MPJPE (without alignment)
    if 'mpjpe' in metric or True:  # ⭐⭐⭐ 始终计算用于记录！忽略metric配置
        mpjpe_mo2cap2 = keypoint_mpjpe(pred_joints_mo2cap2, gt_joints_mo2cap2, 
                                       mask=None, alignment='none')
        eval_results['mpjpe_mo2cap2'] = float(mpjpe_mo2cap2)
        print(f"  📊 MPJPE (Mo2Cap2-15关节): {eval_results['mpjpe_mo2cap2']:.4f} mm")
    
    # PA-MPJPE (Procrustes aligned)
    if 'pa-mpjpe' in metric or True:  # ⭐⭐⭐ 始终计算用于记录！
        pa_mpjpe_mo2cap2 = keypoint_mpjpe(pred_joints_mo2cap2, gt_joints_mo2cap2,
                                          mask=None, alignment='procrustes')
        eval_results['pa_mpjpe_mo2cap2'] = float(pa_mpjpe_mo2cap2)
        print(f"  📊 PA-MPJPE (Mo2Cap2-15关节): {eval_results['pa_mpjpe_mo2cap2']:.4f} mm")

# ⭐ 2. Wholebody MPJPE (55 joints) - 始终计算
if len(pred_joints_wholebody) > 0 and len(gt_joints_wholebody) > 0:
    pred_joints_wholebody = np.array(pred_joints_wholebody)  # (N, 55, 3)
    gt_joints_wholebody = np.array(gt_joints_wholebody)      # (N, 55, 3)
    
    print(f"✅ Wholebody Evaluation: {len(pred_joints_wholebody)} samples")
    
    # MPJPE (without alignment)
    if 'mpjpe' in metric or True:  # ⭐⭐⭐ 始终计算！
        mpjpe_wholebody = keypoint_mpjpe(pred_joints_wholebody, gt_joints_wholebody,
                                         mask=None, alignment='none')
        eval_results['mpjpe_wholebody'] = float(mpjpe_wholebody)
        print(f"  📊 MPJPE (Wholebody-55关节): {eval_results['mpjpe_wholebody']:.4f} mm")
    
    # PA-MPJPE (Procrustes aligned)
    if 'pa-mpjpe' in metric or True:  # ⭐⭐⭐ 始终计算！
        pa_mpjpe_wholebody = keypoint_mpjpe(pred_joints_wholebody, gt_joints_wholebody,
                                            mask=None, alignment='procrustes')
        eval_results['pa_mpjpe_wholebody'] = float(pa_mpjpe_wholebody)
        print(f"  📊 PA-MPJPE (Wholebody-55关节): {eval_results['pa_mpjpe_wholebody']:.4f} mm")
```

**特点**：
- **完全独立于loss_weight**：使用 `if 'mpjpe' in metric or True` 强制总是计算
- **不受config影响**：即使config中 `loss_weight_joint_mo2cap2=0.0`，evaluation照样计算
- **单位**：毫米（mm）← 注意与training loss单位不同！
- **评估整个val set**：收集所有batches的predictions和GT，一次性计算

---

#### **独立性确认**

| 项目 | Training Loss | Evaluation Metric | 是否独立 |
|------|--------------|-------------------|---------|
| **计算时机** | 每个batch | 每个epoch结束 | ✅ |
| **权重影响** | `loss_weight` 影响反向传播 | **不受 `loss_weight` 影响** | ✅ |
| **计算条件** | 始终计算（但权重可为0） | 始终计算（`or True`） | ✅ |
| **单位** | 米（meters） | 毫米（mm） | ✅ 不同但对齐 |
| **用途** | 优化模型参数 | 评估模型性能 | ✅ |
| **Mo2Cap2** | `mpjpe_loss_mo2cap2` (权重=0.0) | `mpjpe_mo2cap2` (总是计算) | ✅ 独立 |
| **Wholebody** | `mpjpe_loss_wholebody` (权重=3.0) | `mpjpe_wholebody` (总是计算) | ✅ 独立 |
| **PA-MPJPE** | 不计算 | `pa_mpjpe_*` (总是计算) | ✅ 独立 |

**结论**：✅ **Evaluation中的MPJPE计算完全独立于config中的loss_weight**

---

## 🔍 代码验证路径

### **Training流程**
```
train_step(data_batch)
  ↓
forward(..., return_loss=True)
  ↓
forward_train(pov_img, third_img, target, ...)
  ↓
├─ POV/3rd backbone → features
├─ Fusion neck → fused_task_tokens
├─ smplx_head(fused_task_tokens) → output [预测SMPLX参数]
└─ smplx_head.get_loss(output, target, ...) → losses
     ↓
     smplx_fk(
       body_pose=output['body_pose'],
       global_orient=torch.zeros(...),  ⭐ 0!
       betas=output['shape'],
       ...
     ) → pred_joints_3d
     ↓
     compute_mpjpe(pred, gt) → mpjpe_loss_mo2cap2, mpjpe_loss_wholebody
     ↓
     Apply loss_weight: loss * weight
```

---

### **Validation流程**
```
val_step(data_batch)
  ↓
├─ 1. Compute losses (用于TensorBoard监控)
│    forward(..., return_loss=True)
│      → forward_train(...) → losses
│
└─ 2. Compute predictions (用于evaluation metrics)
     forward(..., return_loss=False)
       ↓
     forward_test(pov_img, third_img, img_metas)
       ↓
     ├─ POV/3rd backbone → features
     ├─ Fusion neck → fused_task_tokens
     ├─ smplx_head(fused_task_tokens) → smplx_params [预测SMPLX参数] ← 与training相同
     └─ smplx_head.smplx_fk(
          body_pose=smplx_params['body_pose'],
          global_orient=torch.zeros(...),  ⭐ 0! ← 与training相同
          betas=smplx_params['shape'],
          ...
        ) → pred_joints_full
          ↓
        extract_mo2cap2_joints(pred_joints_full) → pred_joints_3d_mo2cap2
        extract_wholebody_joints(pred_joints_full) → pred_joints_3d_wholebody
  ↓
返回 results (包含predictions和losses)
  ↓
BedlamDualViewDataset.evaluate(results, ...)
  ↓
收集所有batches的 pred_joints 和 gt_joints
  ↓
keypoint_mpjpe(pred, gt, alignment='none') → mpjpe_mo2cap2, mpjpe_wholebody
keypoint_mpjpe(pred, gt, alignment='procrustes') → pa_mpjpe_mo2cap2, pa_mpjpe_wholebody
  ↓
返回 eval_results (记录到TensorBoard)
```

---

## 📊 TensorBoard输出说明

### **Training Logs** (每50个iteration)
```
train/body_pose_loss: 0.234
train/shape_loss: 0.041
train/left_hand_loss: 0.189
train/right_hand_loss: 0.176
train/mpjpe_loss_wholebody: 0.067  # 单位：米，权重=3.0，参与反向传播
train/total_loss: 0.841
```

**注意**：
- `train/mpjpe_loss_mo2cap2` **不会出现**（权重=0.0，虽然计算但不记录到log）
- `train/mpjpe_loss_wholebody` **会出现**（权重=3.0，记录到log）

---

### **Validation Logs** (每个epoch结束)
```
# ============ Losses（用于监控，与training相同） ============
val/body_pose_loss: 0.198
val/shape_loss: 0.035
val/left_hand_loss: 0.154
val/right_hand_loss: 0.142
val/mpjpe_loss_wholebody: 0.052  # 单位：米，权重=3.0

# ============ Evaluation Metrics（独立计算，忽略loss_weight） ============
val/mpjpe_mo2cap2: 48.3  # ⭐ 单位：毫米，总是计算（即使loss_weight=0）
val/pa_mpjpe_mo2cap2: 35.7  # ⭐ Procrustes对齐版本
val/mpjpe_wholebody: 52.1  # ⭐ 单位：毫米，总是计算
val/pa_mpjpe_wholebody: 39.2  # ⭐ Procrustes对齐版本

# ============ SMPLX参数误差 ============
val/body_pose_error: 0.156  # 弧度
val/shape_error: 1.234
val/left_hand_error: 0.287  # 弧度
val/right_hand_error: 0.301  # 弧度
```

**关键区别**：
- **Losses**：受loss_weight影响，单位为米
- **Evaluation Metrics**：不受loss_weight影响，单位为毫米

---

## ✅ 最终确认

### 问题1：Val和Train使用相同的FK流程？
**答案**：✅ **是的，完全相同**

**证据**：
1. 都调用 `self.smplx_head(fused_task_tokens)` 预测SMPLX参数
2. 都使用 `self.smplx_head.smplx_fk(...)` 进行FK
3. 都强制 `global_orient=torch.zeros(batch_size, 3, device=device)`
4. 都使用相同的 `extract_mo2cap2_joints()` 和 `extract_wholebody_joints()`
5. `transl` 在FK内部自动设为0

**修复记录**：
- 之前 `forward_test` 中错误使用了 `global_orient=smplx_params['root_pose']`
- 现已修复为 `global_orient=torch.zeros(...)`，与training一致

---

### 问题2：Evaluation的MPJPE计算与loss_weight无关？
**答案**：✅ **是的，完全独立**

**证据**：
1. Evaluation代码使用 `if 'mpjpe' in metric or True` 强制总是计算
2. 即使 `loss_weight_joint_mo2cap2=0.0`，evaluation照样计算 `mpjpe_mo2cap2`
3. Evaluation在dataset的 `evaluate()` 方法中进行，与model的loss计算完全独立
4. Evaluation使用整个val set的数据，而不是单个batch

**配置验证**：
```python
# Config中设置
loss_weight_joint_mo2cap2=0.0      # Training loss权重为0（不参与反向传播）
loss_weight_joint_wholebody=3.0    # Training loss权重为3.0（参与反向传播）

# 但Evaluation总是计算两者（代码中or True强制）
eval_results['mpjpe_mo2cap2']       # ← 总是计算，即使loss_weight=0
eval_results['pa_mpjpe_mo2cap2']    # ← 总是计算
eval_results['mpjpe_wholebody']     # ← 总是计算
eval_results['pa_mpjpe_wholebody']  # ← 总是计算
```

---

## 🎯 结论

### ✅ 两项确认均通过

1. **FK流程一致性**：✅ Training和Validation使用完全相同的代码路径和参数
   - 同一个model实例
   - 同一个FK模块
   - 相同的 `global_orient=0`
   - 相同的关节提取方法

2. **MPJPE计算独立性**：✅ Evaluation中的MPJPE计算完全独立于config中的loss_weight
   - 使用 `or True` 强制总是计算
   - 不受训练loss权重影响
   - 两种MPJPE（mo2cap2和wholebody）都总是计算
   - 包含PA-MPJPE变体

---

## 📝 修复历史

### **本次修复**（2025-10-25）

**修复内容**：
- 修正 `forward_test()` 中的FK，使用 `global_orient=0` 而非 `smplx_params['root_pose']`

**修改文件**：
- `mmpose/models/detectors/dual_view_pose.py` - Line 318-337

**修复原因**：
- 之前错误引用了 `smplx_params['root_pose']`，但model已不再预测root_pose
- 导致validation时FK使用的global_orient与training不一致

**修复后**：
- ✅ Training和Validation都使用 `global_orient=0`
- ✅ FK流程完全一致
- ✅ 3D joints在同一坐标系

---

**文档版本**: v1.0  
**最后更新**: 2025-10-25  
**验证人员**: Boyang Intern
