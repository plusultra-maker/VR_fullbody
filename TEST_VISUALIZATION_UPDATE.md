# Test & Visualization Update (2025-11-05)

## 问题描述

训练阶段已经正常工作，但test阶段需要更新以支持新的joint sets输出和可视化。

## 更新内容

### 1. ✅ 添加 `extract_wholebody_joints()` 方法

**文件**: `mmpose/utils/smplx_utils.py`

```python
def extract_wholebody_joints(self, joints_3d):
    """
    从SMPLX 127个关节中提取Wholebody 55个关节 (已弃用，仅保留用于兼容性)
    
    Wholebody = Body (25) + Left Hand (15) + Right Hand (15)
    注意：这个方法已弃用，新代码应使用拆分版本：
    - extract_body_joints() -> (B, 25, 3)
    - extract_left_hand_local_joints() -> (B, 15, 3) wrist-local
    - extract_right_hand_local_joints() -> (B, 15, 3) wrist-local
    
    Args:
        joints_3d (Tensor): SMPLX joints (B, 127, 3)
    
    Returns:
        wholebody_joints (Tensor): Wholebody joints (B, 55, 3)
    """
    # 取前55个关节：Body(0-24) + Left Hand(25-39) + Right Hand(40-54)
    return joints_3d[:, :55, :]
```

**原因**: `forward_test()` 中需要计算wholebody joints用于兼容性和整体可视化。

---

### 2. ✅ 更新可视化脚本支持手部local joints

**文件**: `tools/visualize_val_predictions.py`

#### 添加手部local joints定义

```python
# === Hand Local Joints (15关节，wrist-local) 定义 ===
HAND_LOCAL_JOINT_NAMES = [
    'index1', 'index2', 'index3',
    'middle1', 'middle2', 'middle3',
    'pinky1', 'pinky2', 'pinky3',
    'ring1', 'ring2', 'ring3',
    'thumb1', 'thumb2', 'thumb3',
]

# 手部local chains（相对于wrist，索引0表示wrist在原点）
HAND_LOCAL_CHAINS = [
    [0, 1, 2],    # index
    [3, 4, 5],    # middle
    [6, 7, 8],    # pinky
    [9, 10, 11],  # ring
    [12, 13, 14], # thumb
]
```

#### 更新 `visualize_comparison()` 函数

添加对 `left_hand_local` 和 `right_hand_local` 的支持：

```python
elif joint_type in ['left_hand_local', 'right_hand_local']:
    connections = get_connections_from_chains(HAND_LOCAL_CHAINS)
    joint_names = HAND_LOCAL_JOINT_NAMES
    marker_size = 6
```

#### 更新主循环可视化逻辑

添加左右手local joints的可视化：

```python
# 4. ⭐ 可视化Left Hand Local关节
if 'gt_joints_left_hand' in sample and 'pred_joints_left_hand' in sample:
    gt_left_hand = sample['gt_joints_left_hand']
    pred_left_hand = sample['pred_joints_left_hand']
    
    output_html = html_dir / f'sample_{sample_idx:04d}_left_hand.html'
    mean_err, max_err = visualize_comparison(
        gt_left_hand, pred_left_hand, 'left_hand_local',
        f'Sample {sample_idx} - Left Hand Local (15 joints, wrist-centered)',
        str(output_html)
    )
    left_hand_errors.append(mean_err)
    print(f"     Left Hand Local MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")

# 5. ⭐ 可视化Right Hand Local关节
if 'gt_joints_right_hand' in sample and 'pred_joints_right_hand' in sample:
    gt_right_hand = sample['gt_joints_right_hand']
    pred_right_hand = sample['pred_joints_right_hand']
    
    output_html = html_dir / f'sample_{sample_idx:04d}_right_hand.html'
    mean_err, max_err = visualize_comparison(
        gt_right_hand, pred_right_hand, 'right_hand_local',
        f'Sample {sample_idx} - Right Hand Local (15 joints, wrist-centered)',
        str(output_html)
    )
    right_hand_errors.append(mean_err)
    print(f"     Right Hand Local MPJPE: {mean_err:.4f} mm (max: {max_err:.4f} mm)")
```

#### 更新统计信息输出

```python
if left_hand_errors:
    print(f"\n⭐ Left Hand Local MPJPE:")
    print(f"  Mean: {np.mean(left_hand_errors):.4f} mm")
    print(f"  Std:  {np.std(left_hand_errors):.4f} mm")
    print(f"  Min:  {np.min(left_hand_errors):.4f} mm")
    print(f"  Max:  {np.max(left_hand_errors):.4f} mm")

if right_hand_errors:
    print(f"\n⭐ Right Hand Local MPJPE:")
    print(f"  Mean: {np.mean(right_hand_errors):.4f} mm")
    print(f"  Std:  {np.std(right_hand_errors):.4f} mm")
    print(f"  Min:  {np.min(right_hand_errors):.4f} mm")
    print(f"  Max:  {np.max(right_hand_errors):.4f} mm")
```

---

### 3. ✅ 添加保存预测结果功能

**文件**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`

#### 在 `evaluate()` 方法末尾添加保存逻辑

```python
# ⭐⭐⭐ 保存预测结果用于可视化 ⭐⭐⭐
save_predictions = kwargs.get('save_predictions', False)
if save_predictions:
    save_dir = kwargs.get('save_predictions_dir', './visualizations/val_predictions')
    num_samples = kwargs.get('save_num_samples', 10)
    self._save_predictions_for_visualization(
        outputs, save_dir, num_samples,
        pred_joints_mo2cap2, gt_joints_mo2cap2,
        pred_joints_wholebody, gt_joints_wholebody,
        pred_joints_left_hand, gt_joints_left_hand,
        pred_joints_right_hand, gt_joints_right_hand
    )
```

#### 添加 `_save_predictions_for_visualization()` 方法

这个方法会：
1. 随机选择 `num_samples` 个样本
2. 收集每个样本的：
   - POV和第三人称图片路径
   - Mo2cap2 joints (pred + GT)
   - Wholebody joints (pred + GT)
   - Left hand local joints (pred + GT) ⭐ NEW
   - Right hand local joints (pred + GT) ⭐ NEW
   - SMPLX参数 (pred + GT)
3. 保存为PKL文件到 `save_predictions_dir/val_predictions.pkl`

---

## 使用方法

### 1. 运行Test（保存预测结果）

在config中设置：

```python
evaluation = dict(
    interval=1,
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],
    compute_loss=True,
    # ⭐⭐⭐ 新增：保存预测结果用于可视化 ⭐⭐⭐
    save_predictions=True,  # 设置为True时保存预测结果
    save_predictions_dir='./visualizations/val_predictions',  # 保存目录
    save_num_samples=10,  # 随机保存多少个样本
)
```

或通过命令行覆盖：

```bash
CUDA_VISIBLE_DEVICES=5 python tools/test.py \
    configs/egofullbody/bedlam_dual_view_test.py \
    work_dirs/bedlam_dual_view_train/20251104_015040/latest.pth \
    --cfg-options evaluation.save_predictions=True \
                  evaluation.save_predictions_dir='./visualizations/val_predictions' \
                  evaluation.save_num_samples=20
```

### 2. 运行可视化

```bash
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/val_predictions/val_predictions.pkl \
    --output-dir ./visualizations/val_predictions_viz \
    --samples 10
```

### 3. 查看结果

可视化输出包括：

```
visualizations/val_predictions_viz/
├── images/
│   ├── sample_0000_images.png          # POV + 3rd view 图片
│   ├── sample_0001_images.png
│   └── ...
├── html/
│   ├── sample_0000_mo2cap2.html        # Mo2cap2 (15关节) 3D可视化
│   ├── sample_0000_wholebody.html      # Wholebody (55关节) 3D可视化
│   ├── sample_0000_left_hand.html      # ⭐ 左手local (15关节) 3D可视化
│   ├── sample_0000_right_hand.html     # ⭐ 右手local (15关节) 3D可视化
│   └── ...
└── smplx_params/
    ├── sample_0000_pred_smplx.npz      # 预测的SMPLX参数
    ├── sample_0000_gt_smplx.npz        # GT SMPLX参数
    └── ...
```

---

## 输出的Joint Sets总结

| Joint Set | 数量 | 坐标系 | 用途 | 文件名 |
|-----------|------|--------|------|--------|
| **Mo2cap2** | 15 | Neck-centered | Baseline对比 | `*_mo2cap2.html` |
| **Wholebody** | 55 | Pelvis-centered | 整体可视化 | `*_wholebody.html` |
| **Left Hand Local** | 15 | Left wrist-centered | 左手精细评估 | `*_left_hand.html` ⭐ |
| **Right Hand Local** | 15 | Right wrist-centered | 右手精细评估 | `*_right_hand.html` ⭐ |
| **Body** | 25 | Pelvis-centered | 仅训练loss使用 | - |

---

## 验证清单

- [x] Training阶段正常运行（不受影响）
- [x] `extract_wholebody_joints()` 方法已添加
- [x] `forward_test()` 输出所有joint types
- [x] `evaluate()` 方法支持保存预测结果
- [x] 可视化脚本支持hand local joints
- [x] Config中可配置保存选项

---

## 下一步

1. 运行test.sh确认无报错
2. 运行可视化脚本查看效果
3. 检查hand local joints的MPJPE是否合理
4. 如果效果好，可以增加保存样本数量（如50-100个）

---

## 兼容性说明

✅ **Training阶段完全不受影响**：
- 所有修改仅影响test/evaluation阶段
- `forward_train()` 逻辑未改动
- Loss计算逻辑未改动
- TensorBoard logging未改动

✅ **向后兼容**：
- 保留了wholebody joints输出（虽然已弃用）
- 保留了mo2cap2 joints输出（用于baseline对比）
- 新增的hand local joints不影响现有功能

---

## 已知问题

无

---

## 更新日期

2025-11-05
