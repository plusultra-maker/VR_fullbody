# Global Orient = 0 对齐说明文档

## 📋 问题背景

**发现的问题**：
- Preprocessing时使用了真实的 `global_orient` (~90°旋转) 进行SMPLX FK
- Training时模型不预测 `global_orient`（只预测 body_pose, betas, hand_pose）
- 导致GT 3D joints和预测的3D joints在**不同的坐标系**中
- **结果**：3D joint loss高达1000+米（正常应该是1-10米）

**根本原因**：
- Preprocessing的3D joints在**全局坐标系**（有90°旋转）
- Training的3D joints在**局部坐标系**（无旋转，global_orient=0）
- 两者不在同一坐标系 → loss无法优化

---

## ✅ 解决方案

### 1. **数据侧修复** (Preprocessing)

**文件**：`scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py`

**修改位置**：`smplx_forward()` 函数（第443-490行）

**关键修改**：
```python
def smplx_forward(smplx_model, smplx_params, device='cuda'):
    """
    SMPLX前向传播，获取3D关节位置
    
    ⭐⭐⭐ 重要修改：强制 global_orient=0 以对齐训练时的FK ⭐⭐⭐
    """
    # ⭐ 强制 global_orient=0，与训练时FK对齐
    global_orient_zero = torch.zeros(1, 3, device=device)
    
    # SMPLX前向
    output = smplx_model(
        body_pose=to_tensor(smplx_params['body_pose']).reshape(1, -1),
        betas=to_tensor(smplx_params['betas']).unsqueeze(0),
        global_orient=global_orient_zero,  # ⭐ 强制为0（不使用原始值）
        transl=to_tensor(smplx_params['transl']).unsqueeze(0),
        # ... 其他参数
    )
    
    joints_3d = output.joints[0].detach().cpu().numpy()
    return joints_3d
```

**效果**：
- 生成的PKL文件中，`mo2cap2_local_joints` 和 `wholebody_local_joints` 都在**局部坐标系**
- 局部坐标系定义：pelvis (关节0) 为原点，无全局旋转

---

### 2. **模型侧修复** (Training)

**文件**：`mmpose/models/heads/body_rotation_net_v2.py`

**修改1**：删除root_pose预测（第51-207行的 `__init__` 方法）
```python
# ❌ 删除了 self.root_pose_head
# Model现在只预测：
# - body_pose (63 dims)
# - shape/betas (10 dims)
# - left_hand_pose (45 dims)
# - right_hand_pose (45 dims)
```

**修改2**：forward()不返回root_pose（第209-277行）
```python
def forward(self, fused_task_tokens):
    # ❌ 删除了 root_pose = self.root_pose_head(body_input)
    
    return {
        # 'root_pose': removed!  # ❌
        'body_pose': body_pose,
        'shape': shape_param,
        'left_hand_pose': left_hand_pose,
        'right_hand_pose': right_hand_pose,
    }
```

**修改3**：get_loss()中FK使用global_orient=0（第282-398行）
```python
def get_loss(self, output, target, ...):
    # ⭐ 构建FK参数时，强制 global_orient=0
    smplx_params_full = {
        'body_pose': output['body_pose'],
        'global_orient': torch.zeros(batch_size, 3, device=device),  # ⭐ 强制为0！
        'betas': output['shape'],
        'transl': torch.zeros(batch_size, 3, device=device),  # ⭐ 强制为0！
        'left_hand_pose': output['left_hand_pose'],
        'right_hand_pose': output['right_hand_pose'],
    }
    
    # SMPLX FK: pred params → pred joints
    # 注意：transl在forward()内部自动设为0，不需要传入
    pred_joints_3d = self.smplx_fk(
        body_pose=smplx_params_full['body_pose'],
        global_orient=smplx_params_full['global_orient'],  # ⭐ 0!
        betas=smplx_params_full['betas'],
        left_hand_pose=smplx_params_full['left_hand_pose'],
        right_hand_pose=smplx_params_full['right_hand_pose'],
        # transl 不需要传入，forward()内部会自动设为0
    )
```

---

### 3. **FK工具对齐** (smplx_utils.py)

**文件**：`mmpose/utils/smplx_utils.py`

**关键方法**：
1. **`SMPLXForwardKinematics.forward()`** (第131-187行)
   - 接受 `global_orient` 参数（训练时传入0）
   - 与preprocessing的FK调用完全一致

2. **`extract_mo2cap2_joints()`** (第189-232行)
   - 从SMPLX 127关节提取Mo2Cap2 15关节
   - **减去pelvis位置** → 转换为局部坐标
   - 与preprocessing完全一致

3. **`extract_wholebody_joints()`** (第234-264行)
   - 提取前55个关节（25身体+15左手+15右手）
   - **减去pelvis位置** → 转换为局部坐标
   - 与preprocessing完全一致

**关键代码**：
```python
# Mo2Cap2关节提取
mo2cap2_joints = joints_3d[:, mo2cap2_from_smplx_mapping, :]  # (B, 15, 3)
pelvis_pos = joints_3d[:, 0:1, :]  # (B, 1, 3)
mo2cap2_joints = mo2cap2_joints - pelvis_pos  # ⭐ 局部化

# Wholebody关节提取
wholebody_joints = joints_3d[:, :55, :]  # (B, 55, 3)
pelvis_pos = joints_3d[:, 0:1, :]  # (B, 1, 3)
wholebody_joints = wholebody_joints - pelvis_pos  # ⭐ 局部化
```

---

## 🔍 对齐验证清单

### ✅ Preprocessing（数据生成）
- [x] `smplx_forward()` 使用 `global_orient=0`
- [x] `smplx_forward()` 使用 `transl=原始值`（对局部坐标无影响）
- [x] `extract_mo2cap2_joints()` 减去pelvis位置
- [x] `extract_wholebody_joints()` 减去pelvis位置

### ✅ Training（模型训练）
- [x] Model不预测 `global_orient`
- [x] Model不预测 `transl`
- [x] `get_loss()` 中FK使用 `global_orient=torch.zeros()`
- [x] `get_loss()` 中FK使用 `transl=torch.zeros()`
- [x] `smplx_fk.extract_mo2cap2_joints()` 减去pelvis位置
- [x] `smplx_fk.extract_wholebody_joints()` 减去pelvis位置

### ✅ 一致性检查
- [x] Preprocessing和Training都使用 `global_orient=0`
- [x] Preprocessing和Training都减去pelvis得到局部坐标
- [x] Mo2Cap2关节映射索引完全一致（12,17,19,21,16,18,20,2,5,8,11,1,4,7,10）
- [x] Wholebody关节提取方式完全一致（取前55个关节）
- [x] pelvis索引都是0，减法方式一致

---

## 📐 坐标系定义

### **全局坐标系**（已弃用）
- 原点：世界坐标原点
- 方向：有全局旋转（`global_orient` ≈ 90°）
- 位置：有平移（`transl` ≈ [0, 1.32, 0]）
- **问题**：每个样本的全局姿态不同，难以学习

### **局部坐标系**（当前使用）✅
- 原点：**Pelvis关节位置**（SMPLX关节索引0）
- 方向：**无全局旋转**（`global_orient=0`）
- 位置：**无平移**（`transl=0`）
- **优势**：
  - 所有样本在统一的局部坐标系
  - 只需学习身体姿态（body_pose），不需要学习全局旋转
  - Loss可以有效优化

### **数学表达**
```python
# 原始SMPLX FK输出（全局坐标）
joints_global = SMPLX_FK(
    body_pose=body_pose,
    global_orient=global_orient,  # 真实值（~90°）
    betas=betas,
    transl=transl  # 真实值（~1.32m Y轴）
)

# 转换为局部坐标（当前使用）
joints_local = SMPLX_FK(
    body_pose=body_pose,
    global_orient=0,  # ⭐ 强制为0
    betas=betas,
    transl=0  # ⭐ 强制为0（或任意值，会被pelvis减法消除）
)
# 减去pelvis（关节0）得到真正的局部坐标
joints_local = joints_local - joints_local[0]  # pelvis在原点
```

---

## 📊 3D Joint Loss的物理意义

### 1. **MPJPE (Mean Per Joint Position Error)**

**定义**：
```python
mpjpe = mean(||pred_joints - gt_joints||_2)
```
- `pred_joints`: 预测的3D关节位置 (B, N, 3)，单位：**米**
- `gt_joints`: GT 3D关节位置 (B, N, 3)，单位：**米**
- `||·||_2`: 欧几里得距离（L2 norm）

**物理意义**：
- **平均每个关节的3D位置误差**（单位：米）
- 衡量预测关节和GT关节的**绝对位置差异**
- **不对齐根关节**（`align_root=False`）

**示例**：
```
MPJPE = 0.05 米 (5 cm)
→ 平均每个关节的预测位置与GT位置相差5厘米
```

**数值范围**：
- **优秀**：< 0.05m (5cm)
- **良好**：0.05-0.10m (5-10cm)
- **可接受**：0.10-0.20m (10-20cm)
- **较差**：> 0.20m (20cm)
- **异常**：> 1.0m (100cm) → 说明有bug（例如坐标系不对齐）

---

### 2. **PA-MPJPE (Procrustes Aligned MPJPE)**

**定义**：
```python
# 1. 对齐根关节（平移）
pred_aligned = pred_joints - pred_joints[:, 0:1, :]  # 减去pelvis
gt_aligned = gt_joints - gt_joints[:, 0:1, :]

# 2. Procrustes对齐（旋转+缩放）
pred_procrustes = procrustes_align(pred_aligned, gt_aligned)

# 3. 计算MPJPE
pa_mpjpe = mean(||pred_procrustes - gt_aligned||_2)
```

**物理意义**：
- **消除全局旋转和缩放后的关节位置误差**
- 只衡量**关节间相对位置的准确性**（姿态形状）
- 不考虑全局位置、朝向、尺度

**示例**：
```
PA-MPJPE = 0.03 米 (3 cm)
→ 身体姿态的相对形状与GT相差3厘米
→ 但可能整体朝向或位置不对
```

**对比**：
```
MPJPE = 0.10m, PA-MPJPE = 0.03m
→ 关节相对位置很准（姿态对）
→ 但全局位置或朝向有偏差

MPJPE = 0.10m, PA-MPJPE = 0.08m
→ 不仅全局位置偏，姿态形状也不准
```

---

### 3. **在我们系统中的应用**

#### **Training Loss**
```python
# configs/egofullbody/bedlam_dual_view_train.py
loss_weight_joint_mo2cap2=0.0,     # Mo2Cap2 15-joint MPJPE (未使用)
loss_weight_joint_wholebody=3.0,   # Wholebody 55-joint MPJPE (使用)
```

**Loss计算**：
```python
# body_rotation_net_v2.py get_loss()
pred_joints_wholebody = self.smplx_fk.extract_wholebody_joints(pred_joints_3d)
mpjpe_wholebody, _ = compute_mpjpe(
    pred_joints_wholebody,      # (B, 55, 3) 预测关节（局部坐标）
    target_joints_3d_wholebody, # (B, 55, 3) GT关节（局部坐标）
    align_root=False            # ⭐ 不对齐根关节（已经在局部坐标系）
)
losses['mpjpe_loss_wholebody'] = mpjpe_wholebody * 3.0  # 权重3.0
```

**物理意义**：
- **直接优化55个关节的绝对位置**
- 包括：25个身体关节 + 15个左手关节 + 15个右手关节
- 由于已经在**局部坐标系**（pelvis为原点），不需要再对齐根关节
- Loss单位：**米**（不是毫米！）

#### **Evaluation Metrics**
```python
# evaluation配置
metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error']
```

**评估时计算**：
1. **MPJPE**：绝对位置误差（局部坐标系）
   - 衡量整体预测精度
   - 包含身体、手部所有关节

2. **PA-MPJPE**：Procrustes对齐后的误差
   - 衡量姿态相对形状的准确性
   - 消除全局旋转/缩放的影响

3. **SMPLX参数误差**：
   - `body_pose_error`: L1(pred_body_pose, gt_body_pose) [弧度]
   - `shape_error`: L1(pred_betas, gt_betas)
   - `hand_pose_error`: L1(pred_hand_pose, gt_hand_pose) [弧度]

---

### 4. **局部坐标系的优势**

#### **为什么使用局部坐标系？**

**问题场景**：
- 不同样本的人物位置不同（transl不同）
- 不同样本的人物朝向不同（global_orient不同）
- 如果用全局坐标，网络需要学习：
  1. 人物在世界空间的位置（transl）
  2. 人物的全局朝向（global_orient）
  3. 身体的局部姿态（body_pose）
  4. 手部的姿态（hand_pose）

**解决方案**：使用局部坐标系
```python
# 1. 强制 global_orient=0 → 消除全局旋转差异
# 2. 减去pelvis位置 → 消除全局平移差异
joints_local = joints - joints[0]  # pelvis在原点

# 网络只需学习：
# - body_pose (21个关节旋转)
# - hand_pose (左手15个关节 + 右手15个关节)
# - betas (10个形状参数)
```

**优势**：
- ✅ 简化学习任务（不需要预测全局位置和朝向）
- ✅ 所有样本在统一坐标系（pelvis为原点，朝向一致）
- ✅ Loss可以有效优化（不会被全局位置/朝向的差异干扰）
- ✅ 与VR应用场景匹配（VR中只需要相对姿态，不需要世界坐标）

---

## 🎯 训练预期效果

### **修复前**（Bug状态）
```
Epoch 1:
  mpjpe_loss_wholebody: 1234.56 米  ← 异常！
  body_pose_loss: 0.5
  shape_loss: 0.1
  Total loss: 3705.68
```
**原因**：GT在全局坐标系（有90°旋转），预测在局部坐标系 → 坐标系不对齐

### **修复后**（正常状态）
```
Epoch 1:
  mpjpe_loss_wholebody: 0.15 米 (15 cm)  ← 正常初始误差
  body_pose_loss: 0.5
  shape_loss: 0.1
  Total loss: 1.05

Epoch 20:
  mpjpe_loss_wholebody: 0.05 米 (5 cm)  ← 优化中
  body_pose_loss: 0.1
  shape_loss: 0.05
  Total loss: 0.30

Epoch 40:
  mpjpe_loss_wholebody: 0.03 米 (3 cm)  ← 收敛
  body_pose_loss: 0.05
  shape_loss: 0.02
  Total loss: 0.16
```

---

## 📝 使用指南

### **重新生成数据集**（推荐）
```bash
# 使用修复后的preprocessing脚本生成新的PKL
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir /path/to/images_pov \
    --third_img_dir /path/to/images_3rd \
    --smplx_dir /path/to/smplx_annotations \
    --smplx_model_dir /path/to/human_models \
    --output_pkl data/bedlam_dual/annotations/bedlam_dual_full.pkl

# 生成train/val/test split
python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
    --input_pkl data/bedlam_dual/annotations/bedlam_dual_full.pkl \
    --output_dir data/bedlam_dual/annotations
```

### **修复已有数据集**（快速方案）
```bash
# 使用fix脚本修复已有的PKL文件
python scripts/dataset_preprocess/fix_3d_joints_global_orient.py \
    --input_pkl data/bedlam_dual/annotations/bedlam_dual_full.pkl \
    --output_pkl data/bedlam_dual/annotations/bedlam_dual_full_fixed.pkl \
    --smplx_model_dir human_models
```

### **训练新模型**
```bash
# 使用修复后的数据和模型训练
CUDA_VISIBLE_DEVICES=4 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_train.py
```

---

## 🔧 Debug检查清单

如果训练时出现问题，检查：

### 1. **Loss异常高（>100米）**
- [ ] 检查preprocessing是否使用 `global_orient=0`
- [ ] 检查model的 `get_loss()` 是否使用 `global_orient=torch.zeros()`
- [ ] 检查pelvis减法是否一致

### 2. **Loss不下降**
- [ ] 检查loss权重配置（`loss_weight_joint_wholebody`）
- [ ] 检查数据加载是否正确（可视化几个样本）
- [ ] 检查梯度是否正常（`torch.autograd.grad_check`）

### 3. **Evaluation指标异常**
- [ ] 检查evaluation时的3D joint提取方法
- [ ] 检查是否使用了正确的PKL文件（修复后的）
- [ ] 检查坐标系是否一致

---

## 📚 相关文件

### **Preprocessing**
- `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py` - 主预处理脚本 ✅ 已修复
- `scripts/dataset_preprocess/fix_3d_joints_global_orient.py` - 修复脚本（用于已有数据）

### **Training**
- `mmpose/models/heads/body_rotation_net_v2.py` - SMPLX回归头 ✅ 已修复
- `mmpose/utils/smplx_utils.py` - FK工具 ✅ 已对齐
- `configs/egofullbody/bedlam_dual_view_train.py` - 训练配置

### **Evaluation**
- `mmpose/models/detectors/dual_view_pose.py` - Dual-view检测器
- `mmpose/datasets/datasets/egocentric/bedlam_dual_view.py` - 数据集类

---

## ✅ 总结

### **关键修改**
1. ✅ Preprocessing: `global_orient=0` 强制为0
2. ✅ Model: 不预测root_pose，FK使用 `global_orient=torch.zeros()`
3. ✅ Utils: FK和关节提取完全对齐

### **坐标系统一**
- 所有3D joints都在**局部坐标系**（pelvis为原点，无全局旋转）
- GT和预测在**同一坐标系**，loss可以正常优化

### **物理意义明确**
- **MPJPE**: 绝对位置误差（单位：米）
- **PA-MPJPE**: 相对形状误差（消除全局旋转/缩放）
- **Loss正常范围**: 初始0.1-0.2米，收敛到0.03-0.05米

---

**文档版本**: v1.0  
**最后更新**: 2025-10-25  
**维护者**: Boyang Intern
