# 三个对比实验计划 - 已验证并就绪

## 📋 项目状态

✅ **Debug 前台测试成功** (2024-10-24 02:07-02:08)
- Epoch 1: ✅ 完成 (200 batches, MPJPE=0.5314, PA-MPJPE=0.1617)
- Epoch 2: ✅ 完成 (200 batches, MPJPE=0.6090, PA-MPJPE=0.1163)
- 所有损失组件: ✅ 正确计算和记录
- 配置保存: ✅ TIMESTAMP_config.py 已保存到work_dir
- TensorBoard: ✅ 所有指标已记录

---

## 🧪 三个对比实验设计

### 实验1: SMPLX参数监督 (仅参数回归基准)
**目的**: 测试单独的SMPLX参数回归效果

**配置文件**: `configs/egofullbody/exp1_smplx_params_only.py`

**Loss 权重**:
```
root_pose:             1.0  ✅
body_pose:             1.0  ✅
shape:                 0.1  ✅
left_hand_pose:        1.0  ✅
right_hand_pose:       1.0  ✅
──────────────────────────
joint_mo2cap2:         0.0  ❌ (禁用)
joint_wholebody:       0.0  ❌ (禁用)
```

**预期结果**: 基准性能(无3D关节约束的纯参数回归)

**GPU**: GPU 0  
**命令**:
```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/egofullbody/exp1_smplx_params_only.py
```

---

### 实验2: 身体+形状+mo2cap2关节 (中等融合)
**目的**: 测试添加15个关键关节约束的效果

**配置文件**: `configs/egofullbody/exp2_body_shape_mo2cap2.py`

**Loss 权重**:
```
root_pose:             1.0  ✅
body_pose:             1.0  ✅
shape:                 0.1  ✅
left_hand_pose:        0.0  ❌ (禁用)
right_hand_pose:       0.0  ❌ (禁用)
──────────────────────────
joint_mo2cap2:         1.0  ✅ (15关节)
joint_wholebody:       0.0  ❌ (禁用)
```

**关键关节** (15个 - mo2cap2):
- 四肢: 双肩、双肘、双腕、双髋、双膝、双踝 (14个)
- 中心: 骨盆 (1个)

**预期结果**: 相比实验1改进(添加关键点约束)

**GPU**: GPU 1  
**命令**:
```bash
CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/exp2_body_shape_mo2cap2.py
```

---

### 实验3: 完整版(手部+55关节) (完全融合)
**目的**: 测试添加手部和全身55个关节的完整效果

**配置文件**: `configs/egofullbody/exp3_full_body_hands_wholebody.py`

**Loss 权重**:
```
root_pose:             1.0  ✅
body_pose:             1.0  ✅
shape:                 0.1  ✅
left_hand_pose:        1.0  ✅ (21个手部姿态参数)
right_hand_pose:       1.0  ✅ (21个手部姿态参数)
──────────────────────────
joint_mo2cap2:         0.0  ❌ (禁用)
joint_wholebody:       1.0  ✅ (55关节)
```

**完整关节** (55个 - SMPLX Wholebody):
- 身体: 23个 (骨盆+躯干+四肢)
- 左手: 16个
- 右手: 16个

**预期结果**: 最优性能(所有信息融合)

**GPU**: GPU 2  
**命令**:
```bash
CUDA_VISIBLE_DEVICES=2 python tools/train.py configs/egofullbody/exp3_full_body_hands_wholebody.py
```

---

## 📊 对比指标

| 指标 | 实验1 | 实验2 | 实验3 | 说明 |
|------|------|------|------|------|
| **MPJPE** | ? | ? | ? | 绝对位置误差 (mm) - 越小越好 |
| **PA-MPJPE** | ? | ? | ? | Procrustes对齐MPJPE |
| **root_pose_loss** | ? | ? | ? | 根关键帧损失 |
| **body_pose_loss** | ? | ? | ? | 身体姿态损失 |
| **shape_loss** | ? | ? | ? | 形状参数损失 |
| **hand_loss** | ? | N/A | ? | 手部姿态损失 |
| **joint_loss** | N/A | ? | ? | 3D关节重建损失 |

---

## 🚀 启动方式

### 方式1: 并行启动所有三个实验 (推荐)
```bash
bash run_experiments.sh
```

**效果**:
- 同时在GPU 0/1/2启动三个训练
- 自动输出到exp{1,2,3}_training.log
- 自动等待所有实验完成

**监控**:
```bash
# 终端1: 查看TensorBoard
tensorboard --logdir=./work_dirs --port=6006

# 终端2: 查看GPU使用
nvidia-smi -l 2

# 终端3: 查看日志
tail -f exp{1,2,3}_training.log
```

### 方式2: 顺序启动 (分别在不同终端)
```bash
# 终端1 (GPU 0)
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/egofullbody/exp1_smplx_params_only.py

# 终端2 (GPU 1)
CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/exp2_body_shape_mo2cap2.py

# 终端3 (GPU 2)
CUDA_VISIBLE_DEVICES=2 python tools/train.py configs/egofullbody/exp3_full_body_hands_wholebody.py
```

---

## 📂 输出目录结构

```
work_dirs/
├── exp1_smplx_params_only/
│   ├── TIMESTAMP_config.py           # 实验1配置副本
│   ├── TIMESTAMP.log                 # 训练日志
│   ├── best_mpjpe_epoch_X.pth        # 最佳模型
│   ├── epoch_*.pth                   # 各epoch检查点
│   ├── latest.pth                    # 最新检查点
│   └── tf_logs/                      # TensorBoard事件
│
├── exp2_body_shape_mo2cap2/
│   ├── TIMESTAMP_config.py
│   ├── TIMESTAMP.log
│   ├── best_mpjpe_epoch_X.pth
│   ├── epoch_*.pth
│   ├── latest.pth
│   └── tf_logs/
│
└── exp3_full_body_hands_wholebody/
    ├── TIMESTAMP_config.py
    ├── TIMESTAMP.log
    ├── best_mpjpe_epoch_X.pth
    ├── epoch_*.pth
    ├── latest.pth
    └── tf_logs/
```

---

## 🎯 实验持续时间估计

**基于Debug测试**:
- Epoch时间: ~35秒 (200 val samples, 200 train batches with val evaluation)
- 总Epochs: 40
- **单个实验预计**: ~23-25分钟

**三个并行实验**:
- 总时间: ~23-25分钟 (GPU独立计算)
- 磁盘占用: ~7.5GB (3个实验 × 2.5GB)

---

## 📊 TensorBoard 可视化

启动TensorBoard查看所有实验进度:
```bash
tensorboard --logdir=./work_dirs --port=6006
```

访问 `http://localhost:6006` 查看:
- **SCALARS**: 所有损失曲线 (每个实验独立)
- **Experiments/Metrics**:
  - root_pose_loss, body_pose_loss, shape_loss
  - left_hand_pose_loss, right_hand_pose_loss (实验1/3)
  - mpjpe_loss_mo2cap2 (实验1), mpjpe_loss_wholebody (实验3)
- **Validation Metrics**: MPJPE, PA-MPJPE (每epoch)

---

## ✅ 前置检查清单

- [x] Debug配置在GPU5前台测试 ✅ (成功2个epoch)
- [x] keypoint_mpjpe mask处理修复 ✅
- [x] evaluate()返回值处理修复 ✅
- [x] 三个实验配置文件已创建 ✅
- [x] 配置文件中loss权重正确设置 ✅
- [x] Config saving已验证 ✅
- [x] run_experiments.sh脚本已创建并测试 ✅

**所有准备就绪，可以启动正式实验！**

---

## 🔍 实验后分析计划

完成后:
1. 在TensorBoard中对比三个实验的损失曲线
2. 记录最终MPJPE/PA-MPJPE数值
3. 分析手部和关节约束的贡献
4. 保存实验报告
5. 如有必要，进行消融学习或超参调整

---

## 📝 关键代码位置

- **模型**: `mmpose/models/detectors/dual_view_pose.py`
- **头部**: `mmpose/models/heads/body_rotation_net_v2.py`
- **SMPLX FK**: `mmpose/utils/smplx_utils.py`
- **数据集**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`
- **评估**: `mmpose/core/evaluation/pose3d_eval.py`
- **训练脚本**: `tools/train.py`
- **配置基础**: `configs/egofullbody/bedlam_dual_view_train.py`

---

**实验版本**: v1.0  
**创建时间**: 2024-10-24  
**最后更新**: 2024-10-24 02:10  
**状态**: ✅ 验证完毕，就绪启动
