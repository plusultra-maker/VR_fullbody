# 评估指标详细说明

本文档详细解释了模型评估中使用的各类指标及其含义。

## 目录

1. [3D关节错误 (Joint Error)](#3d关节错误)
2. [SMPLX参数错误 (Parameter Error)](#smplx参数错误)
3. [训练时的损失 (Training Losses)](#训练时的损失)
4. [验证时的损失 (Validation Losses)](#验证时的损失)

---

## 3D关节错误

### MPJPE (Mean Per-Joint Position Error)

**定义**: 
$$\text{MPJPE} = \frac{1}{NKV} \sum_{n=1}^{N} \sum_{k=1}^{K} v_k \| \hat{\mathbf{j}}_{n,k} - \mathbf{j}_{n,k} \|_2$$

其中：
- $N$ = 样本数
- $K$ = 关节数 (Mo2Cap2: 15关节)
- $v_k$ = 关节可见性掩码 (1 if visible, 0 if not)
- $\hat{\mathbf{j}}_{n,k}$ = 预测的第$n$个样本第$k$个关节位置
- $\mathbf{j}_{n,k}$ = GT的第$n$个样本第$k$个关节位置

**含义**:
- **直观**: 预测关节与真实关节位置的平均欧氏距离
- **单位**: 毫米 (mm)
- **范围**: 0-∞ (通常 < 100mm)
- **更好**: 越小越好
- **对齐方法**: **无** (直接计算)

**例子**:
```
MPJPE = 0.5314 mm
↑ 表示平均来说，预测的关节位置与GT差异 0.5mm（一个样本中所有15个关节的平均）
```

### PA-MPJPE (Procrustes-Aligned MPJPE)

**定义**: 先对预测进行Procrustes对齐（包括平移、旋转、缩放），再计算MPJPE

$$\text{PA-MPJPE} = \min_{R,s,\mathbf{t}} \frac{1}{NKV} \sum_{n=1}^{N} \sum_{k=1}^{K} v_k \| s \cdot R \hat{\mathbf{j}}_{n,k} + \mathbf{t} - \mathbf{j}_{n,k} \|_2$$

其中：
- $R$ = 最优旋转矩阵
- $s$ = 最优缩放因子
- $\mathbf{t}$ = 最优平移向量

**含义**:
- **目的**: 移除掉由于全局坐标系差异导致的误差，只关注**相对姿态**的准确性
- **对齐方法**: **Procrustes** (平移 + 旋转 + 缩放)
- **通常**: PA-MPJPE < MPJPE (因为去除了位置偏差)
- **使用场景**: 评估姿态估计的准确性，不关心全局位置

**例子**:
```
MPJPE = 0.5314 mm
PA-MPJPE = 0.1617 mm
↑ 对齐后误差大幅下降，说明全局位置有偏差但相对姿态很准确
```

### 3D关节种类

在本项目中使用了两种3D关节集合：

#### Mo2Cap2 (15关节)
```
索引    关节名称
0       腰部 (Pelvis)
1       右大腿 (R_Hip)
2       右膝盖 (R_Knee)
3       右踝 (R_Ankle)
4       左大腿 (L_Hip)
5       左膝盖 (L_Knee)
6       左踝 (L_Ankle)
7       腰椎 (Spine1)
8       胸椎 (Spine2)
9       脖子 (Neck)
10      头 (Head)
11      右肩 (R_Shoulder)
12      右肘 (R_Elbow)
13      左肩 (L_Shoulder)
14      左肘 (L_Elbow)
```
- **用途**: 快速评估身体主要部分的姿态
- **在本项目中**: 主要关节误差指标

#### Wholebody (55关节)
```
包含：
- 17个身体关节 (与COCO相同的17关节 + 一些扩展)
- 21个左手关节
- 21个右手关节
```
- **用途**: 完整的全身姿态评估，包括手指
- **在本项目中**: 可选的更细粒度评估

---

## SMPLX参数错误

### 参数定义

SMPLX模型有以下参数：

| 参数名称 | 维度 | 含义 |
|---------|-----|------|
| `global_orient` | 3 | 全局身体方向 (root rotation) |
| `body_pose` | 63 | 身体姿态 (21个关节 × 3轴) |
| `betas` | 10 | 身体形状参数 |
| `left_hand_pose` | 45 | 左手姿态 (15个关节 × 3轴) |
| `right_hand_pose` | 45 | 右手姿态 (15个关节 × 3轴) |
| `transl` | 3 | 平移向量 (全局位置) |

### 计算指标

#### MSE (Mean Squared Error)
$$\text{MSE} = \frac{1}{N \cdot D} \sum_{n=1}^{N} \sum_{d=1}^{D} (\hat{\theta}_{n,d} - \theta_{n,d})^2$$

**使用**: 敏感于大的误差

#### MAE (Mean Absolute Error)
$$\text{MAE} = \frac{1}{N \cdot D} \sum_{n=1}^{N} \sum_{d=1}^{D} |\hat{\theta}_{n,d} - \theta_{n,d}|$$

**使用**: 对离群值更鲁棒

### 评估输出示例

```
📊 SMPLX参数误差计算:
    - body_pose: MSE=0.000234, MAE=0.010543
    - global_orient: MSE=0.001892, MAE=0.032194
    - betas: MSE=0.000156, MAE=0.008234
    - left_hand_pose: MSE=0.000089, MAE=0.005123
    - right_hand_pose: MSE=0.000091, MAE=0.005432
```

**解释**:
- MSE越小越好（对大误差更敏感）
- MAE越小越好（对小误差更稳定）
- body_pose通常是最重要的，因为它影响整体姿态

---

## 训练时的损失

训练过程中计算的7种损失：

### 1. root_pose_loss (全局方向损失)
- **权重**: `loss_weight_root_pose` (默认: 0.0)
- **计算对象**: `global_orient` (3维)
- **损失类型**: MSE
- **作用**: 约束身体的全局旋转方向

### 2. body_pose_loss (身体姿态损失)
- **权重**: `loss_weight_body_pose` (默认: 1.0)
- **计算对象**: `body_pose` (63维)
- **损失类型**: MSE
- **作用**: 约束身体各关节的旋转

### 3. shape_loss (身体形状损失)
- **权重**: `loss_weight_shape` (默认: 0.1)
- **计算对象**: `betas` (10维)
- **损失类型**: MSE
- **作用**: 约束身体形状参数

### 4. left_hand_pose_loss (左手姿态损失)
- **权重**: `loss_weight_left_hand` (默认: 1.0)
- **计算对象**: `left_hand_pose` (45维)
- **损失类型**: MSE
- **作用**: 约束左手手指的旋转

### 5. right_hand_pose_loss (右手姿态损失)
- **权重**: `loss_weight_right_hand` (默认: 1.0)
- **计算对象**: `right_hand_pose` (45维)
- **损失类型**: MSE
- **作用**: 约束右手手指的旋转

### 6. mpjpe_loss_mo2cap2 (3D关节损失-Mo2Cap2)
- **权重**: `loss_weight_joint_mo2cap2` (默认: 0.0)
- **计算对象**: 15个Mo2Cap2关节的位置
- **损失类型**: MPJPE (L2范数)
- **作用**: 直接约束3D关节位置，提高空间准确性

### 7. mpjpe_loss_wholebody (3D关节损失-Wholebody)
- **权重**: `loss_weight_joint_wholebody` (默认: 0.0)
- **计算对象**: 55个Wholebody关节的位置
- **损失类型**: MPJPE (L2范数)
- **作用**: 完整的3D关节约束

**总损失**:
$$\text{Loss}_{\text{total}} = \sum_{i=1}^{7} w_i \cdot \text{Loss}_i$$

---

## 验证时的损失

验证阶段记录两类损失：

### 1. 预测误差指标 (Prediction Metrics)
在 `evaluate()` 函数中计算，保存在日志中：
- `mpjpe`: Mo2Cap2 3D关节MPJPE
- `pa-mpjpe`: Procrustes对齐后的MPJPE
- `mse_body_pose`, `mae_body_pose`: 身体姿态参数误差
- `mse_shape`, `mae_shape`: 形状参数误差
- `mse_left_hand_pose`, `mae_left_hand_pose`: 左手参数误差
- `mse_right_hand_pose`, `mae_right_hand_pose`: 右手参数误差

### 2. 验证集损失 (Validation Losses)
由 `EvalLossHook` 计算，评估整个验证集上的平均损失：
- `val/root_pose_loss`
- `val/body_pose_loss`
- `val/shape_loss`
- `val/left_hand_pose_loss`
- `val/right_hand_pose_loss`

**日志输出示例**:
```
2025-10-24 02:07:35 - mmpose - INFO - Best mpjpe is 0.5314 at 1 epoch.
2025-10-24 02:07:41 - mmpose - INFO - Computing validation losses...
✅ Evaluation: 200 samples, pred_shape=(200, 15, 3), gt_shape=(200, 15, 3)
📊 MPJPE (3D关节误差, mo2cap2-15关节): 0.5314 mm
📊 PA-MPJPE (Procrustes对齐后): 0.1617 mm
📊 SMPLX参数误差计算:
    - body_pose: MSE=0.000234, MAE=0.010543
    - global_orient: MSE=0.001892, MAE=0.032194
    - betas: MSE=0.000156, MAE=0.008234
    - left_hand_pose: MSE=0.000089, MAE=0.005123
    - right_hand_pose: MSE=0.000091, MAE=0.005432

2025-10-24 02:07:41 - mmpose - INFO - Validation losses - root_pose_loss: 1.0027, 
body_pose_loss: 0.1748, shape_loss: 0.0714, left_hand_pose_loss: 0.1623, 
right_hand_pose_loss: 0.2237
```

---

## 实验对比中的指标含义

### 实验1: SMPLX参数监督 (无3D关节loss)
```python
loss_weight_root_pose=0.0          # 关闭
loss_weight_body_pose=1.0
loss_weight_shape=0.1
loss_weight_left_hand=1.0
loss_weight_right_hand=1.0
loss_weight_joint_mo2cap2=0.0      # 关闭关节loss
loss_weight_joint_wholebody=0.0    # 关闭关节loss
```

**预期**: MPJPE会较高，因为没有直接约束3D关节位置

### 实验2: 身体+形状+Mo2Cap2关节
```python
loss_weight_root_pose=0.0
loss_weight_body_pose=1.0
loss_weight_shape=0.1
loss_weight_left_hand=0.0          # 关闭手部
loss_weight_right_hand=0.0         # 关闭手部
loss_weight_joint_mo2cap2=1.0      # 启用Mo2Cap2关节
loss_weight_joint_wholebody=0.0
```

**预期**: MPJPE应该明显下降，因为有关节约束

### 实验3: 完整版 (所有参数 + Wholebody关节)
```python
loss_weight_root_pose=1.0          # 启用root pose
loss_weight_body_pose=1.0
loss_weight_shape=0.1
loss_weight_left_hand=1.0
loss_weight_right_hand=1.0
loss_weight_joint_mo2cap2=0.0
loss_weight_joint_wholebody=1.0    # 启用55关节
```

**预期**: 全面的约束，MPJPE和所有参数误差应该最小

---

## TensorBoard可视化

所有这些指标都会自动记录到TensorBoard中，可以通过以下命令查看：

```bash
tensorboard --logdir=./work_dirs --port=6006
```

在TensorBoard中会看到：
1. **标量图表 (Scalars)**:
   - `loss` (总损失)
   - `root_pose_loss`, `body_pose_loss` 等各个损失
   - `val/mpjpe`, `val/pa-mpjpe` (验证集指标)
   - `val/mse_body_pose`, `val/mae_body_pose` 等参数误差

2. **图像 (Images)**: (如果实现)
   - 预测的骨架可视化
   - 3D关节位置对比

---

## 快速参考

| 指标 | 单位 | 更好值 | 说明 |
|-----|-----|--------|------|
| MPJPE | mm | < 50 | 3D关节位置误差 |
| PA-MPJPE | mm | < 20 | 对齐后关节误差 |
| MSE_body_pose | - | < 0.001 | 身体姿态参数误差 |
| MAE_body_pose | rad | < 0.05 | 身体姿态参数误差（更稳健） |
| 训练损失 | - | 递减趋势 | 应该单调下降 |
| 验证损失 | - | 递减后稳定 | 可能有波动 |

