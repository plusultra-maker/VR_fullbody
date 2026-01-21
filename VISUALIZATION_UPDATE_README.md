# Visualization Script Update

## 修改概述

更新了 `tools/visualize_val_predictions.py` 脚本以支持新模型的joints预测结果可视化。

## 主要修改

### 1. **Joints数量更新**
- **Body Joints**: 从29个更新为 **25个** （pelvis-centered）
- **Hand Joints**: 保持 **15个** 每只手（wrist-local）
- **Wholebody**: 55个 = Body(25) + Left Hand(15) + Right Hand(15)

### 2. **新增Body-Only可视化**
添加了独立的Body joints（25个关节）可视化类型，与Hand joints分开展示。

可视化类型包括：
- `body`: 25关节body骨架（不包含手）
- `left_hand_local`: 15关节左手（wrist-local）
- `right_hand_local`: 15关节右手（wrist-local）
- `wholebody`: 55关节全身（body+hands拼接）
- `mo2cap2`: 15关节（如果数据中有）

### 3. **随机采样功能**
- 默认从所有样本中**随机选择20个**进行可视化
- 可通过 `--samples N` 指定数量
- 使用 `--seed` 参数保证可复现性（默认seed=42）

### 4. **完整输出内容**
每个样本生成：
- **原图展示**: POV和第三人称视角的原始图片（PNG）
- **3D可视化**: GT vs Prediction的交互式HTML（可旋转查看）
  - Body only (25 joints)
  - Left hand local (15 joints)
  - Right hand local (15 joints)  
  - Wholebody (55 joints)
- **SMPLX参数**: NPZ格式保存（可选）

## 使用方法

### 基础使用（默认20个样本）
```bash
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/rp_fullseq_predictions/val_predictions.pkl
```

### 自定义采样数量
```bash
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/rp_fullseq_predictions/val_predictions.pkl \
    --samples 50 \
    --seed 123
```

### 指定输出目录
```bash
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/rp_fullseq_predictions/val_predictions.pkl \
    --output-dir ./my_viz_output \
    --samples 20
```

## 输出结构

```
visualizations/rp_fullseq_predictions_viz/
├── images/                      # 原始图片（PNG）
│   ├── sample_0000_images.png
│   ├── sample_0042_images.png
│   └── ...
├── html/                        # 3D可视化（HTML）
│   ├── sample_0000_body.html
│   ├── sample_0000_left_hand.html
│   ├── sample_0000_right_hand.html
│   ├── sample_0000_wholebody.html
│   └── ...
└── smplx_params/               # SMPLX参数（NPZ）
    ├── sample_0000_pred_smplx.npz
    ├── sample_0000_gt_smplx.npz
    └── ...
```

## 数据格式要求

PKL文件应包含以下字段（每个sample）：

**必需字段：**
- `pred_joints_body`: (25, 3) - Body预测
- `gt_joints_body`: (25, 3) - Body GT
- `pred_joints_left_hand`: (15, 3) - 左手预测（wrist-local）
- `gt_joints_left_hand`: (15, 3) - 左手GT
- `pred_joints_right_hand`: (15, 3) - 右手预测（wrist-local）
- `gt_joints_right_hand`: (15, 3) - 右手GT

**可选字段：**
- `pov_image_file`: POV图片路径
- `third_image_file`: 第三人称图片路径
- `pred_joints_wholebody`: (55, 3) - 全身预测
- `gt_joints_wholebody`: (55, 3) - 全身GT
- `pred_smplx_params`: dict - SMPLX参数预测
- `gt_smplx_params`: dict - SMPLX参数GT

## 测试脚本

使用 `test_visualization.py` 验证PKL文件结构：

```bash
python test_visualization.py ./visualizations/rp_fullseq_predictions/val_predictions.pkl
```

输出示例：
```
================================================================================
Testing PKL Structure for Visualization
================================================================================

📂 Loading: ./visualizations/rp_fullseq_predictions/val_predictions.pkl
   ✅ Loaded 1000 samples

📊 First sample keys: ['pov_image_file', 'third_image_file', 'sample_idx', ...]

--------------------------------------------------------------------------------
Checking Required Fields:
--------------------------------------------------------------------------------
✅ pov_image_file: /path/to/image.jpg
✅ third_image_file: /path/to/image.jpg
✅ gt_joints_body: shape (25, 3)
✅ pred_joints_body: shape (25, 3)
✅ gt_joints_left_hand: shape (15, 3)
✅ pred_joints_left_hand: shape (15, 3)
...
```

## 统计输出

脚本会输出各个joint set的MPJPE统计：

```
================================================================================
📊 Summary Statistics
================================================================================
⭐ Body (25 joints) MPJPE:
  Mean: 45.23 mm
  Std:  12.45 mm
  Min:  25.67 mm
  Max:  89.34 mm

⭐ Left Hand Local (15 joints) MPJPE:
  Mean: 12.34 mm
  Std:  5.67 mm
  Min:  5.23 mm
  Max:  28.91 mm

⭐ Right Hand Local (15 joints) MPJPE:
  Mean: 13.45 mm
  Std:  6.12 mm
  Min:  6.01 mm
  Max:  31.23 mm

Wholebody (55 joints) MPJPE:
  Mean: 38.76 mm
  Std:  10.23 mm
  Min:  20.45 mm
  Max:  75.68 mm
```

## 集成到推理脚本

已在 `test_for_output_full_sequence_npz.sh` 中启用可视化：

```bash
# 可视化预测结果（随机采样20个样本）
echo "Visualizing predictions (20 random samples)..."
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/rp_fullseq_predictions/val_predictions.pkl \
    --output-dir ./visualizations/rp_fullseq_predictions_viz \
    --samples 20
```

## 注意事项

1. **Joints坐标系**：
   - Body joints: pelvis-centered
   - Hand joints: wrist-local
   
2. **Wholebody拼接**：
   - 如果数据中没有 `wholebody` 字段，可通过拼接body+hands生成
   - Wrist索引：left=20, right=21

3. **可视化性能**：
   - 生成HTML文件可能较大（每个约1-2MB）
   - 建议不要一次性可视化过多样本（推荐20-50个）

4. **浏览器查看**：
   - 直接用浏览器打开HTML文件
   - 支持3D旋转、缩放、hover显示关节名称

## 更新日期

2026-01-20
