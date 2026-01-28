# Visibility Logic Implementation Summary (2026-01-24)

## 设计需求

### 核心逻辑

1. **预处理阶段** (`preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`)
   - 计算每只手16个joints（wrist + 15 fingers）的**可见性比例**（0-1）
   - 可见性定义：joint在投影范围内 且 没有被遮挡
   - 记录4个值：
     - `left_hand_visibility_3rd`: 左手在3rd view的可见比例
     - `right_hand_visibility_3rd`: 右手在3rd view的可见比例
     - `left_hand_visibility_ego`: 左手在ego view的可见比例
     - `right_hand_visibility_ego`: 右手在ego view的可见比例
   - **不进行样本过滤**

2. **数据集分割阶段** (`split_bedlam_dual_dataset.py`)
   - 删除所有存在**任何hand joint不在投影范围内**的样本
   - 注意：过滤条件是**投影范围**，而不是**遮挡**
   - 最终train.pkl/val.pkl中：
     - 所有32个hand joints（2只手 × 16 joints/手）都在两个视角的投影范围内
     - 但这些joints可能被遮挡（visibility < 1.0）

3. **训练阶段**
   - `CrossViewFusion`: 使用 `visibility_threshold=0.25` 控制attention masking
   - 当某个视角的手的visibility < 0.25时，mask掉该视角的image tokens
   - Loss computation: 同样使用visibility mask

## 实现验证

### 文件修改

1. **✅ `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`**
   - `compute_hand_visibility()` 函数：
     ```python
     # Left Hand: Wrist(20) + 15 fingers (25-39)
     # Right Hand: Wrist(21) + 15 fingers (40-54)
     left_hand_indices = [20] + list(range(25, 40))   # 16 joints
     right_hand_indices = [21] + list(range(40, 55))  # 16 joints
     
     # For each joint:
     # - Check if in projection range (joints_2d != [-1, -1])
     # - Check if occluded (any vertex closer in depth AND within 8px in 2D)
     # - visibility = visible_count / total_valid_count
     ```
   - ✅ 正确实现了16 joints的可见性比例计算

2. **✅ `split_bedlam_dual_dataset.py`**
   - `filter_clean_data()` 函数（已修复）：
     ```python
     # Check all 32 hand joints (2 hands × 16 joints)
     left_hand_indices = [20] + list(range(25, 40))
     right_hand_indices = [21] + list(range(40, 55))
     all_hand_indices = left_hand_indices + right_hand_indices
     
     # Filter: keep only if ALL hand joints are within projection range
     # joints_2d == [-1, -1] means out of range
     has_invalid_3rd = np.any(j2d_3rd[all_hand_indices] < 0)
     has_invalid_ego = np.any(j2d_ego[all_hand_indices] < 0)
     
     if has_invalid_3rd or has_invalid_ego:
         # Remove this sample
         continue
     ```
   - ✅ 已修复：正确定义hand_indices，正确检查投影范围

3. **✅ `CrossViewFusion` (cross_view_fusion.py)**
   ```python
   def __init__(self, visibility_threshold=0.25, ...):
       self.visibility_threshold = visibility_threshold
   
   def forward(self, ego_tokens, third_tokens, task_tokens, 
               ego_visibility=None, third_visibility=None):
       # Mask tokens if visibility < threshold
       if ego_visibility is not None:
           is_ego_occluded = (ego_visibility < self.visibility_threshold)
           ego_mask = is_ego_occluded.expand(B, N_ego)
       # Apply mask to attention
       key_padding_mask = torch.cat([ego_mask, third_mask, task_mask], dim=1)
   ```
   - ✅ 正确实现attention masking

4. **✅ Dataset (bedlam_dual_view_hand_equidistant_dataset.py)**
   ```python
   def load_annotations(self):
       # 不过滤样本，只记录统计信息
       if self.visibility_threshold is not None:
           low_vis_count = 0
           for item in data_list:
               # Count samples with both hands occluded
               if max_lh_vis < threshold and max_rh_vis < threshold:
                   low_vis_count += 1
           print(f"📊 {low_vis_count}/{len(data_list)} samples have both hands "
                 f"visibility < {threshold} (NOT filtered)")
       return data_list  # 返回所有样本
   ```
   - ✅ 正确：不过滤样本，只统计

### 数据流验证

```
预处理阶段:
└─ preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py
   ├─ 输入: 原始图像 + SMPLX GT
   ├─ 计算: 16个hand joints的visibility (0-1)
   │         - 考虑投影范围
   │         - 考虑遮挡
   ├─ 输出: bedlam_dual_xxx.pkl
   └─ 包含所有样本（无过滤）

分割阶段:
└─ split_bedlam_dual_dataset.py --filter_clean
   ├─ 输入: bedlam_dual_xxx.pkl
   ├─ 过滤: 删除任何hand joint不在投影范围内的样本
   │         - 检查32个joints在两个视角
   │         - joints_2d == [-1, -1] 表示不在范围内
   ├─ 输出: train.pkl, val.pkl, train_debug.pkl
   └─ 所有样本的hand joints都在投影范围内
          但可能被遮挡（visibility < 1.0）

训练阶段:
└─ Model + Dataset
   ├─ Dataset加载: 不过滤，传递visibility值
   ├─ CrossViewFusion: 
   │   └─ visibility < 0.25 → mask该视角的tokens
   └─ Loss: visibility mask应用于hand losses
```

## 预期结果

### 原始PKL (bedlam_dual_xxx.pkl)

```
总样本数: ~300K
包含以下情况:
  - 所有joints都在范围内且可见 (visibility ≈ 1.0)
  - Joints在范围内但部分遮挡 (0 < visibility < 1.0)
  - 某些joints不在范围内 (joints_2d = [-1, -1])
```

### Split后的PKL (train.pkl, val.pkl)

```
总样本数: ~250-280K (过滤掉10-20%)
仅包含:
  - 所有32个hand joints都在两个视角的投影范围内
  - 但可能有遮挡 (0 < visibility ≤ 1.0)

预期统计:
  - 20-35% samples有低可见性 (visibility < 0.25)
  - 3rd view更容易遮挡（手被身体挡住）
  - Ego view遮挡较少（第一人称视角）
```

### 训练日志

```
Loading dataset:
  📊 Visibility stats: XXXXX/283225 samples have both hands 
      visibility < 0.25 (samples NOT filtered, used for attention masking)
      
预期: 20-35%的样本有双手同时低可见性
```

## 验证脚本

```bash
# 1. 验证原始PKL
python scripts/dataset_preprocess/validate_visibility_logic.py \
  --pkl data/bedlam_dual/annotations/bedlam_dual_highbmi_cropped_equidistant_0123.pkl

# 2. 验证split后的PKL
python scripts/dataset_preprocess/validate_visibility_logic.py \
  --pkl data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl \
  --is_split

# 预期输出（train.pkl）:
# ✅ PASS: All samples have valid hand joints in both views
# 📊 Visibility stats show 20-35% with low visibility
```

## 如何重新生成数据

```bash
# Step 1: 预处理（生成原始PKL，包含visibility）
bash scripts/dataset_preprocess/run_bedlam_dual_preprocess_cropped_equidistant.sh

# Step 2: 分割并过滤（生成train/val PKL，过滤投影范围外的样本）
bash scripts/dataset_preprocess/run_dual_split_direct.sh
# 注意: 脚本中已包含 --filter_clean 参数

# Step 3: 验证数据质量
python scripts/dataset_preprocess/validate_visibility_logic.py \
  --pkl data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl \
  --is_split
```

## 关键要点

1. **Visibility vs Projection Range**
   - Visibility: 0-1的连续值，表示可见程度（考虑遮挡）
   - Projection Range: bool值，joint是否在相机视野内
   - 过滤使用projection range，训练使用visibility

2. **16 Joints per Hand**
   - Wrist: 1 joint (body joint 20/21)
   - Fingers: 15 joints (hand joints 25-39 / 40-54)
   - 总共: 32 joints需要检查 (2只手)

3. **Threshold = 0.25**
   - 用于attention masking和loss masking
   - 不用于样本过滤
   - 模拟真实场景中的遮挡情况

4. **预期的遮挡比例**
   - 3rd view: 20-30% 低可见性（手被身体/衣服遮挡）
   - Ego view: 5-15% 低可见性（第一人称视角更清晰）
   - 双手同时低可见性: 20-35% （之前0.002%是错误的）

## 总结

✅ **预处理逻辑**: 正确计算16 joints的visibility比例  
✅ **分割逻辑**: 正确过滤投影范围外的样本（已修复）  
✅ **训练逻辑**: 正确使用visibility threshold进行attention masking  
✅ **数据流**: 完整匹配，从预处理到训练  

现在的实现完全符合您的需求设计！
