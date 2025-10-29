# 三组对比实验设计

## 实验目的
对比不同loss组合对姿态估计效果的影响，特别关注：
1. SMPLX参数loss vs 3D joint loss
2. 手部姿态的作用
3. Mo2Cap2 (15关节) vs Wholebody (55关节)

---

## 实验1: 纯SMPLX参数监督

**配置文件**: `configs/egofullbody/exp1_smplx_params_only.py`

**Loss权重**:
```python
loss_weight_root_pose = 1.0       # ✅ 启用
loss_weight_body_pose = 1.0       # ✅ 启用
loss_weight_shape = 0.1           # ✅ 启用 (较小,因为shape变化小)
loss_weight_left_hand = 1.0       # ✅ 启用
loss_weight_right_hand = 1.0      # ✅ 启用
loss_weight_joint_mo2cap2 = 0.0   # ❌ 关闭
loss_weight_joint_wholebody = 0.0 # ❌ 关闭
```

**假设**:
- 纯参数监督可能在SMPLX空间学得很好
- 但可能在3D关节位置上不够精确
- 手部可能学习较慢 (因为缺少3D joint约束)

**启动命令**:
```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    configs/egofullbody/exp1_smplx_params_only.py
```

---

## 实验2: Body + Shape + Mo2Cap2关节

**配置文件**: `configs/egofullbody/exp2_body_shape_mo2cap2.py`

**Loss权重**:
```python
loss_weight_root_pose = 1.0       # ✅ 启用
loss_weight_body_pose = 1.0       # ✅ 启用
loss_weight_shape = 0.1           # ✅ 启用
loss_weight_left_hand = 0.0       # ❌ 关闭 (不训练手部)
loss_weight_right_hand = 0.0      # ❌ 关闭 (不训练手部)
loss_weight_joint_mo2cap2 = 1.0   # ✅ 启用 (15个body关节)
loss_weight_joint_wholebody = 0.0 # ❌ 关闭
```

**假设**:
- 3D joint loss提供额外的几何约束
- 15关节的Mo2Cap2覆盖主要body关节
- 不使用手部可以聚焦于body姿态学习
- 训练可能比实验3快 (少了手部)

**启动命令**:
```bash
CUDA_VISIBLE_DEVICES=1 python tools/train.py \
    configs/egofullbody/exp2_body_shape_mo2cap2.py
```

---

## 实验3: 完整版 (Body + Hands + Wholebody)

**配置文件**: `configs/egofullbody/exp3_full_body_hands_wholebody.py`

**Loss权重**:
```python
loss_weight_root_pose = 1.0       # ✅ 启用
loss_weight_body_pose = 1.0       # ✅ 启用
loss_weight_shape = 0.1           # ✅ 启用
loss_weight_left_hand = 1.0       # ✅ 启用 (训练手部)
loss_weight_right_hand = 1.0      # ✅ 启用 (训练手部)
loss_weight_joint_mo2cap2 = 0.0   # ❌ 关闭 (用wholebody代替)
loss_weight_joint_wholebody = 1.0 # ✅ 启用 (55关节包含手部)
```

**假设**:
- 最完整的监督信号
- Wholebody 55关节包含: 25 body + 15 left hand + 15 right hand
- 手部参数loss + 手部关节loss应该能学好手部姿态
- 可能训练最慢但效果最好

**启动命令**:
```bash
CUDA_VISIBLE_DEVICES=2 python tools/train.py \
    configs/egofullbody/exp3_full_body_hands_wholebody.py
```

---

## 对比表格

| 实验 | Root | Body | Shape | Left Hand | Right Hand | Mo2Cap2 | Wholebody | 总Loss项数 |
|------|------|------|-------|-----------|------------|---------|-----------|-----------|
| Exp1 | 1.0  | 1.0  | 0.1   | 1.0       | 1.0        | 0.0     | 0.0       | 5         |
| Exp2 | 1.0  | 1.0  | 0.1   | 0.0       | 0.0        | 1.0     | 0.0       | 4         |
| Exp3 | 1.0  | 1.0  | 0.1   | 1.0       | 1.0        | 0.0     | 1.0       | 6         |

---

## 评估指标

训练完成后，对比以下指标：

### 1. 3D Joint Metrics (主要指标)
- **MPJPE** (Mo2Cap2 15关节): Mean Per Joint Position Error
- **PA-MPJPE** (Mo2Cap2 15关节): Procrustes-Aligned MPJPE
- **Wholebody MPJPE** (55关节): 如果实验3效果好，这个更重要

### 2. SMPLX Parameter Metrics
- Root pose MSE
- Body pose MSE
- Shape MSE
- Hand pose MSE (if applicable)

### 3. 训练效率
- 每个epoch时间
- 收敛速度 (loss下降曲线)
- 内存使用

---

## 结果查看

### 1. TensorBoard可视化
```bash
tensorboard --logdir=./work_dirs --port=6006
```

可以同时加载三个实验的log，进行直接对比。

### 2. 查看保存的config
每个实验的config会自动保存到:
```
work_dirs/exp1_smplx_params_only/TIMESTAMP/TIMESTAMP_config.py
work_dirs/exp2_body_shape_mo2cap2/TIMESTAMP/TIMESTAMP_config.py
work_dirs/exp3_full_body_hands_wholebody/TIMESTAMP/TIMESTAMP_config.py
```

### 3. Checkpoint中的config
每个checkpoint (.pth文件) 的meta字段中也包含完整config:
```python
import torch
checkpoint = torch.load('work_dirs/exp1_smplx_params_only/TIMESTAMP/latest.pth')
print(checkpoint['meta']['config'])
```

---

## 预期结果

### 最可能的排名 (MPJPE从低到高)
1. **Exp3** (完整版): 最好，因为监督最完整
2. **Exp2** (body+mo2cap2): 次之，body部分应该很好
3. **Exp1** (纯参数): 可能稍差，特别是关节位置精度

### 如果Exp1出人意料的好
- 说明SMPLX参数空间已经足够约束姿态
- 可以简化模型，不需要3D joint loss

### 如果Exp2和Exp3差不多
- 说明手部姿态对整体MPJPE影响不大
- 可以用Exp2的设置节省计算

---

## 三个实验并行运行

如果有3个GPU可用:
```bash
# Terminal 1
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    configs/egofullbody/exp1_smplx_params_only.py

# Terminal 2
CUDA_VISIBLE_DEVICES=1 python tools/train.py \
    configs/egofullbody/exp2_body_shape_mo2cap2.py

# Terminal 3
CUDA_VISIBLE_DEVICES=2 python tools/train.py \
    configs/egofullbody/exp3_full_body_hands_wholebody.py

# Terminal 4: TensorBoard
tensorboard --logdir=./work_dirs --port=6006
```

---

## 注意事项

1. **随机种子**: 三个实验应该用相同的种子以便公平对比
   - 可以在启动时添加 `--seed 42`

2. **数据集**: 确保三个实验用完全相同的train/val split

3. **超参数**: 除了loss权重外，其他所有超参数(lr, batch_size等)保持一致

4. **评估**: 使用同一个val set评估，便于对比

5. **早停**: 可以设置early stopping避免过拟合
   - 在evaluation dict中配置

---

## 后续分析

训练完成后，可以做更深入的分析:

1. **错误分析**: 哪些姿态三个实验都预测不好？
2. **可视化**: 在相同样本上对比三个模型的预测
3. **消融实验**: 如果结果有趣，可以做更细致的消融
4. **Loss weight调优**: 根据结果调整各个loss的权重比例

---

生成时间: 2025-01-XX
作者: Boyang Intern
项目: VR Fullbody Pose Estimation
