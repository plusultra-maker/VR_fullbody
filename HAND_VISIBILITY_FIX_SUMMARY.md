# Hand Visibility修复总结

## 问题发现

通过可视化脚本分析发现，数据集中**所有手部bbox都被标记为visible（valid=True）**，没有任何invisible的手，这明显不符合实际情况。

### 统计数据（修复前）：

**Original_RP_FullSeq (189,984 samples)**:
- Left Hand: Visible 94.8%, **Invisible 0.0%** ❌
- Right Hand: Visible 93.0%, **Invisible 0.0%** ❌

**Original_HighBMI (190,126 samples)**:
- Left Hand: Visible 94.4%, **Invisible 0.0%** ❌
- Right Hand: Visible 92.8%, **Invisible 0.0%** ❌

**Merged_Train_Split (283,225 samples)**:
- Left Hand: Visible 99.2%, **Invisible 0.0%** ❌
- Right Hand: Visible 99.5%, **Invisible 0.0%** ❌

⚠️ **Invisible Ratio: 0.00%** - 这表明存在bug！

## 根本原因

在预处理脚本 `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 中：

1. **Visibility计算是正确的**（第681-880行）：
   - 通过`compute_hand_visibility()`函数正确计算手部可见性
   - 返回`hand_vis_ego['left']`和`hand_vis_ego['right']`（0.0-1.0的浮点数）

2. **但Equidistant BBox的valid字段被硬编码**（第627行，修复前）：
   ```python
   return {
       ...
       'valid': True,  # ❌ 硬编码为True，忽略了visibility
       'pixel_bbox': pixel_bbox,
   }
   ```

3. **两者没有关联**：
   - Visibility计算完成后被正确保存到`left_hand_visibility_ego`等字段
   - 但`bbox_ego_*_hand_equid['valid']`字段始终为True
   - 导致训练时所有手部都被当作visible处理

## 修复方案

### 1. 修改`compute_equidistant_hand_bbox()`函数签名

**文件**: `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 第398行

```python
# 修复前
def compute_equidistant_hand_bbox(..., expansion_ratio=1.5):

# 修复后
def compute_equidistant_hand_bbox(..., expansion_ratio=1.5, visibility=1.0):
```

### 2. 修改valid字段的设置逻辑

**文件**: `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 第620-635行

```python
# 修复后
# ⭐⭐ 根据visibility设置valid字段
# 只有当visibility > 0.5（即超过一半的关节可见）时才认为手部有效
is_valid = visibility > 0.5

return {
    'theta_center': float(theta_center),
    'phi_center': float(phi_center),
    'delta_theta': float(delta_theta),
    'delta_pixel_radial': float(delta_pixel_radial),
    'delta_pixel_perp': float(delta_pixel_perp),
    'r_center': float(r_center),
    'cos_theta': float(cos_theta),
    'valid': is_valid,                    # ⭐⭐ 基于visibility设置
    'visibility': float(visibility),       # ⭐⭐ 保存原始visibility值
    'pixel_bbox': pixel_bbox,
}
```

### 3. 调用时传入visibility参数

**文件**: `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py` 第3117-3125行

```python
# 修复后
bbox_ego_left_hand_equid = compute_equidistant_hand_bbox(
    joints_2d_ego[20], joints_2d_ego[25:40], ego_img_w, ego_img_h, f=ego_f, 
    expansion_ratio=hand_bbox_ratio, 
    visibility=hand_vis_ego['left']  # ⭐⭐ 传入visibility
)

bbox_ego_right_hand_equid = compute_equidistant_hand_bbox(
    joints_2d_ego[21], joints_2d_ego[40:55], ego_img_w, ego_img_h, f=ego_f, 
    expansion_ratio=hand_bbox_ratio, 
    visibility=hand_vis_ego['right']  # ⭐⭐ 传入visibility
)
```

## 验证逻辑

修复后的validity判断规则：

| Visibility | Valid Status | 说明 |
|-----------|-------------|------|
| 0.0 - 0.5 | ❌ INVALID | 少于一半的手部关节可见，认为手部被严重遮挡或不可见 |
| 0.5 - 1.0 | ✅ VALID   | 超过一半的手部关节可见，认为手部基本可见 |

### 测试结果

```python
visibility=0.0 → valid=False ❌ INVALID
visibility=0.3 → valid=False ❌ INVALID
visibility=0.5 → valid=False ❌ INVALID  (边界情况)
visibility=0.6 → valid=True ✅ VALID
visibility=0.8 → valid=True ✅ VALID
visibility=1.0 → valid=True ✅ VALID
```

## 下一步操作

### 1. 重新运行预处理脚本

需要重新生成所有数据集的pkl文件：

```bash
# 运行预处理脚本
bash scripts/dataset_preprocess/run_bedlam_dual_preprocess_cropped_equidistant.sh

# 运行split脚本
bash scripts/dataset_preprocess/run_dual_split_direct.sh
```

### 2. 验证修复效果

使用可视化脚本验证：

```bash
python scripts/visualize_hand_visibility.py \
  --pkl_paths \
    data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_equidistant_0123.pkl \
    data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl \
  --names "Original_RP" "Train_Split" \
  --visualize \
  --num_visible 20 \
  --num_invisible 20
```

预期结果：
- **应该有明显数量的invisible hands**（valid=False）
- Invisible ratio应该在5%-15%之间（取决于数据集特性）
- 可视化应该显示被标记为invisible的手确实被遮挡或不在视野中

### 3. 重新训练模型

使用修复后的数据重新训练模型，模型将能够：
- 正确处理被遮挡的手部
- 不会对invisible的手部计算loss
- 提高对手部可见性的鲁棒性

## 修复的文件

1. `/home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`
   - 第398行：函数签名添加`visibility`参数
   - 第620-635行：根据visibility设置valid字段
   - 第3117-3125行：传入visibility参数

2. `/home/boyang_intern/VR_fullbody/scripts/visualize_hand_visibility.py` (新建)
   - 用于验证hand visibility计算的可视化工具

## 相关文档

- [BEDLAM_DUAL_VIEW_QUICKSTART.md](BEDLAM_DUAL_VIEW_QUICKSTART.md) - 数据预处理流程
- [DUAL_VIEW_V2_COMPLETE_SUMMARY_CN.md](DUAL_VIEW_V2_COMPLETE_SUMMARY_CN.md) - Dual view完整总结

## 注意事项

⚠️ **重要**: 所有使用旧数据训练的模型都需要重新训练，因为旧数据中所有手部都被错误地标记为visible。

✅ **已修复的Equidistant Crop问题**: 
- 参见[EQUIDISTANT_HAND_CROP_FIX_SUMMARY.md] - 同时修复了crop几何逻辑问题
- 两个修复相互独立但都很重要
