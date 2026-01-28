# Equidistant 训练配置完成总结

## ✅ 已完成工作

### 1. Config 文件更新
已更新 [bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py](../configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py)：

- **Train Set**: `/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train_debug.pkl` 
  - 3000 samples（约 93 iterations/epoch @ batch_size=32）
  - 用于快速debug和测试

- **Val Set**: `/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl`
  - 31059 samples

- **Image Paths**:
  - Ego View: `/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego`
  - 3rd View: `/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop`

### 2. 可视化脚本
创建 [visualize_equidistant_hand_crop.py](./visualize_equidistant_hand_crop.py)：

- ✅ 成功可视化 20 个样本
- 输出目录: `/home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_equidistant_hand_crop_debug`
- HTML 查看: [index.html](file:///home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_equidistant_hand_crop_debug/index.html)

### 3. 训练脚本
创建 [train_equidistant_debug.sh](./train_equidistant_debug.sh)：
- 使用 train_debug.pkl 进行快速测试
- Work Dir: `/home/boyang_intern/VR_fullbody/work_dirs/bedlam_equidistant_debug`

---

## 🎯 下一步操作

### Step 1: 查看可视化结果
```bash
# 在浏览器中打开
firefox /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_equidistant_hand_crop_debug/index.html
# 或
google-chrome /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_equidistant_hand_crop_debug/index.html
```

**检查项**:
- [ ] Left/Right Hand Crop 是否正确对齐手部区域
- [ ] Equidistant 投影是否保持了手部的几何形状
- [ ] Crop 区域是否包含完整的手部（手指不被截断）
- [ ] BBox Center 标记是否在手部中心附近

### Step 2: 启动训练测试
```bash
# 1. 进入 tmux 会话
tmux new -s train_equidistant

# 2. 激活 conda 环境
source ~/miniconda3/bin/activate VR_egowholemocap

# 3. 运行训练
cd /home/boyang_intern/VR_fullbody
bash scripts/train_equidistant_debug.sh 2>&1 | tee logs/train_equidistant_debug_$(date +%Y%m%d_%H%M%S).log
```

**测试目标**:
- [ ] 训练成功开始（Epoch 1 开始）
- [ ] Dataset 正常加载（3000 samples, ~93 iters）
- [ ] Pipeline 正常工作（无 error）
- [ ] Forward pass 成功（计算 losses）
- [ ] Backward pass 成功（梯度更新）
- [ ] 首个 epoch 结束后 val 阶段正常运行
- [ ] Val 结果正常输出（MPJPE metrics）
- [ ] Epoch 2 正常开始

### Step 3: 监控训练（在另一个终端）
```bash
# 监控 log
tail -f logs/train_equidistant_debug_*.log

# 或查看最新的 work_dirs log
tail -f work_dirs/bedlam_equidistant_debug/*.log

# GPU 监控
watch -n 1 nvidia-smi
```

### Step 4: 训练完成后切换到完整数据集
如果 debug 训练正常，修改 config 使用完整训练集：

```python
# 在 config 中修改
ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl',
# train.pkl: 283225 samples, ~8851 iterations/epoch @ batch_size=32
```

---

## 📊 预期指标（首个 epoch）

由于使用 debug 数据集（3000 samples），指标可能不稳定，主要关注：
- **Shape Loss**: 应该在 0.5~2.0 范围
- **Body MPJPE**: 应该在 0.1~0.3 范围（m）
- **Hand MPJPE**: 可能较高 0.05~0.15（m），因为 hand 更细致
- **IK Losses**: 应该逐渐下降

---

## 🐛 常见问题排查

### 问题 1: ModuleNotFoundError
**解决**: 确保激活了正确的 conda 环境
```bash
source ~/miniconda3/bin/activate VR_egowholemocap
```

### 问题 2: CUDA Out of Memory
**解决**: 降低 batch size
```python
# 在 config 中修改
samples_per_gpu=8,  # 从 16 降到 8
```

### 问题 3: Dataset 加载慢
**解决**: 增加 workers
```python
# 在 config 中修改
workers_per_gpu=8,  # 从 4 增加到 8
```

### 问题 4: Equidistant Crop 错误
**现象**: Hand crop 图像全黑或错位

**排查**:
1. 检查 bbox_equid 参数是否有效
2. 检查 equidistant_cfg 的焦距参数（应该是 326.0）
3. 检查图像中心坐标（应该是 512, 512）

---

## 📝 配置详情

### Model Architecture
- **Detector**: `DualViewJointPoseWithHandEquidistant`
- **Head**: `BodyJointNetWithIKNetGender`
- **BBox Embedding**: 4D/7D → 768 (MLP)
- **Visibility Threshold**: 0.25

### Pipeline
- **Equidistant Hand Crop**: `CropHandImagesEquidistant`
  - Output size: 128×128
  - Focal length: 326.0
  - Image size: 1024×1024
  - Center: (512, 512)

### Training Config
- **Optimizer**: AdamW (lr=1e-4, weight_decay=0.01)
- **Scheduler**: CosineAnnealingLR (T_max=100 epochs)
- **Batch Size**: 16 per GPU
- **Workers**: 4 per GPU
- **Seed**: 42 (deterministic)

---

## 📌 重要文件位置

| 文件 | 路径 |
|------|------|
| Config | `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py` |
| Train PKL (Debug) | `data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train_debug.pkl` |
| Train PKL (Full) | `data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl` |
| Val PKL | `data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl` |
| Visualization | `data/bedlam_dual/vis_equidistant_hand_crop_debug/index.html` |
| Training Script | `scripts/train_equidistant_debug.sh` |
| Work Dir | `work_dirs/bedlam_equidistant_debug/` |

---

## 📧 联系

如有问题请查看:
- [EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md](../EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md)
- [TODO_list.md](../TODO_list.md) (Section 1.23)
