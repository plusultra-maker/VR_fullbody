# Equidistant Model 训练前检查清单

## ✅ 代码实现

- [x] **Config 文件**: `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py`
  - PKL 路径配置正确（使用 `train_debug.pkl`）
  - Equidistant 配置参数设置（focal_length=326.0, center=(512,512)）

- [x] **Dataset**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_hand_equidistant_dataset.py`
  - 支持新字段：gender, bbox_norm, equidistant bbox, camera_pose
  - Gender one-hot encoding

- [x] **Pipeline**: `mmpose/datasets/pipelines/hand_transforms.py`
  - `CropHandImagesEquidistant` 实现正确（✅ 2025-01-24 修正）
  - 与预处理脚本逻辑一致
  - Fallback 机制正常

- [x] **Detector**: `mmpose/models/detectors/dual_view_joint_pose_with_hand_equidistant.py`
  - BBox Embedding 模块 (5个: body + 4手)
  - Projection layers 正确融合 tokens
  - Visibility masking 传递到 head

- [x] **Head**: `mmpose/models/heads/body_joint_net_with_IKNet_gender.py`
  - Gender support in IKNet
  - Visibility masking in loss computation
  - 正确处理 masked loss

- [x] **注册**: 所有新类已在 `__init__.py` 中注册

## ✅ 数据准备

- [x] **PKL 文件生成**
  - Train: 283,225 samples (annotations_dual_cropped_equidistant_0123/train.pkl)
  - Val: 31,059 samples (annotations_dual_cropped_equidistant_0123/val.pkl)
  - **Debug**: 3,000 samples (annotations_dual_cropped_equidistant_0123/train_debug.pkl) ⭐

- [x] **图像路径**
  - Ego: `data/bedlam_dual/images_ego/`
  - 3rd: `data/bedlam_dual/images_3rd_crop/`
  - ✅ Verified 图像可访问

- [x] **字段验证**
  - bbox_ego_left_hand_equid: (7,) array
  - bbox_ego_right_hand_equid: (7,) array
  - gender: 'male' or 'female'
  - bbox_3rd_norm: (4,) normalized
  - ego_camera_pose: dict with R, T
  - joint visibility: (127,)

## ✅ 几何逻辑修正

- [x] **Equidistant Crop 修正** (2025-01-24)
  - Pipeline: `hand_transforms.py` - `_crop_hand_equidistant()` ✅
  - Visualization: `visualize_equidistant_hand_crop.py` ✅
  - 逻辑一致性验证 ✅
  - 可视化结果验证 ✅ (20 samples, 结果正确)

- [x] **文档更新**
  - [EQUIDISTANT_CROP_GEOMETRY_FIX.md](EQUIDISTANT_CROP_GEOMETRY_FIX.md) - 详细几何说明
  - [EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md](EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md) - 更新引用

## 🚀 训练配置

### Debug 训练设置

```python
# Config: bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py
dataset = 'train_debug.pkl'  # 3,000 samples
batch_size = 32
iterations_per_epoch = 93    # 3000 / 32
```

**预期训练时间**（单卡）：
- 1 epoch: ~3-5 分钟（取决于机器）
- 建议先跑 2-3 epochs 验证流程

### 启动命令

```bash
# 在 tmux 中，激活 conda 环境后
cd /home/boyang_intern/VR_fullbody
bash scripts/train_equidistant_debug.sh
```

## 📋 训练验证清单

### 第一个 Batch
- [ ] Dataloader 成功加载数据
- [ ] 所有输入字段存在且 shape 正确
- [ ] Equidistant crop 没有报错
- [ ] Forward pass 成功
- [ ] Loss 计算正常（没有 NaN）

### 第一个 Epoch
- [ ] 所有 93 iters 完成
- [ ] Validation 正常运行
- [ ] Checkpoint 保存成功
- [ ] 内存使用稳定

### 第二个 Epoch
- [ ] 从 checkpoint resume 成功
- [ ] 继续训练正常
- [ ] Loss 趋势合理（应该下降）

## ⚠️ 已知潜在问题

1. **BBox Embedding 维度**
   - Equidistant bbox 是 7D，3rd bbox 是 4D
   - 确认 embedding 层输入维度正确

2. **Gender Encoding**
   - One-hot (2,) 添加到 IKNet input
   - 确认 body: 99D = 10+87+2, hand: 60D = 10+48+2

3. **Visibility Masking**
   - Mask shape: (batch_size,)
   - 用于加权 loss: `(loss * mask).sum() / mask.sum()`

4. **Equidistant Crop**
   - ✅ 已修正几何逻辑
   - Fallback 到 pixel bbox 如果 equidistant invalid
   - 边界情况：r_center < delta_pixel_radial

## 📊 监控指标

### Loss 监控
- `loss_body_joint`: Body joint loss
- `loss_left_hand_joint`, `loss_right_hand_joint`: Hand joint loss
- `loss_body_ik`, `loss_left_hand_ik`, `loss_right_hand_ik`: IK loss
- Total loss 应该在前几个 epochs 明显下降

### 内存监控
- GPU 内存使用
- OOM 风险：如果发生，减少 batch_size

### 时间监控
- 每个 iter 时间（应该稳定）
- 每个 epoch 时间

## 🎯 成功标准

**Minimum Viable Training (MVT)**:
- ✅ 第一个 batch 成功
- ✅ 第一个 epoch 完成
- ✅ Validation 运行无错
- ✅ 第二个 epoch 开始

**Full Debug Training**:
- 训练 10-20 epochs
- Loss 持续下降
- Validation metrics 合理

---

## 📝 备注

- 当前使用 `train_debug.pkl` (3,000 samples) 进行快速验证
- 验证通过后，切换到 `train.pkl` (283,225 samples) 进行完整训练
- Checkpoint 策略：每 1 epoch 保存一次
- 如遇到问题，参考 [EQUIDISTANT_CROP_GEOMETRY_FIX.md](EQUIDISTANT_CROP_GEOMETRY_FIX.md) 和 [EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md](EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md)
