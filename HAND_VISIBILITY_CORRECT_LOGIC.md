# Hand Visibility 正确逻辑说明

## 🎯 设计目标

模拟真实VR场景：双手在视野内，但可能被遮挡（occluded）。

## 📋 三个阶段的逻辑

### 1️⃣ 预处理阶段（Preprocessing）

**文件**: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py`

#### 计算内容：

1. **Visibility（可见性比例）**：
   - 计算每只手16个关节中有多少是可见的
   - 可见的定义：在投影范围内 AND 未被遮挡
   - 返回值：0.0-1.0的浮点数
   - 例如：16个关节中12个可见 → visibility = 0.75

2. **Valid（是否在视野内）**：
   - 判断手是否在相机的投影范围内
   - 只要有至少一个关节在视野内，valid=True
   - 与是否被遮挡**无关**

#### 保存到PKL：

```python
{
    'bbox_ego_left_hand_equid': {
        'theta_center': ...,
        'phi_center': ...,
        'delta_theta': ...,
        'delta_pixel_radial': ...,
        'delta_pixel_perp': ...,
        'r_center': ...,
        'cos_theta': ...,
        'valid': True/False,      # ✅ 是否在视野内（有有效关节）
        'visibility': 0.75,       # ✅ 可见性比例（0-1）
        'pixel_bbox': [x, y, w, h]
    },
    'left_hand_visibility_ego': 0.75,    # 也单独保存一份
    'left_hand_visibility_3rd': 0.82,    # 3rd view的可见性
    ...
}
```

#### 关键代码：

```python
# compute_equidistant_hand_bbox() 函数
def compute_equidistant_hand_bbox(..., visibility=1.0):
    ...
    # ⭐ valid基于是否在视野内（有有效关节）
    num_valid_joints = len(valid_points)
    is_valid = num_valid_joints > 0  # 至少有一个关节在视野内
    
    return {
        ...
        'valid': is_valid,           # 是否在视野内
        'visibility': visibility,    # 遮挡比例（0-1）
    }
```

### 2️⃣ Split阶段（Dataset Splitting）

**文件**: `scripts/dataset_preprocess/split_bedlam_dual_dataset.py`

#### 过滤规则：

**只过滤 valid=False 的样本**（手不在视野内）

- ✅ 保留：双手都在视野内的样本（不管是否被遮挡）
- ❌ 删除：任何一只手不在视野内的样本

#### 目标：

确保训练集中所有样本的双手都在视野范围内，但可能被遮挡。

#### 关键代码：

```python
def filter_clean_data(data_list):
    """只保留双手在视野内的样本"""
    clean_list = []
    for item in data_list:
        # 检查Ego view的手部bbox是否在视野内
        bbox_ego_left = item.get('bbox_ego_left_hand_equid', None)
        bbox_ego_right = item.get('bbox_ego_right_hand_equid', None)
        
        # 检查3rd view的手部bbox是否存在（说明在视野内）
        bbox_3rd_left = item.get('left_hand_bbox_3rd', None)
        bbox_3rd_right = item.get('right_hand_bbox_3rd', None)
        
        # 判断是否所有手都在视野内
        ego_left_valid = bbox_ego_left.get('valid', False) if isinstance(bbox_ego_left, dict) else (bbox_ego_left is not None)
        ego_right_valid = bbox_ego_right.get('valid', False) if isinstance(bbox_ego_right, dict) else (bbox_ego_right is not None)
        third_left_valid = bbox_3rd_left is not None
        third_right_valid = bbox_3rd_right is not None
        
        # 所有手都必须在视野内
        if ego_left_valid and ego_right_valid and third_left_valid and third_right_valid:
            clean_list.append(item)
    
    return clean_list
```

### 3️⃣ 训练阶段（Training）

**文件**: `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py`

#### 使用visibility_threshold：

在CrossViewFusion中根据visibility和threshold决定是否在attention中使用该视角的信息。

#### 配置：

```python
model = dict(
    ...
    fusion_neck=dict(
        type='CrossViewFusion',
        visibility_threshold=0.25,  # ⭐ 阈值
    ),
    ...
)
```

#### 训练时逻辑：

- visibility >= 0.25: 该视角的手部特征参与cross-view attention
- visibility < 0.25: 该视角的手部特征被mask掉，不参与attention

## 📊 数据流程示意

```
预处理 Preprocessing
├─ compute_hand_visibility() 
│  └─ 输出: visibility (0-1浮点数)
│
├─ compute_equidistant_hand_bbox()
│  ├─ 输入: visibility
│  └─ 输出: bbox_equid {'valid': bool, 'visibility': float, ...}
│
└─ 保存到PKL
   ├─ bbox_ego_left_hand_equid['valid'] = True  (在视野内)
   ├─ bbox_ego_left_hand_equid['visibility'] = 0.65
   ├─ left_hand_visibility_ego = 0.65
   └─ left_hand_visibility_3rd = 0.45

                    ↓

Split Filtering
├─ filter_clean_data()
│  └─ 只保留 valid=True 的样本（双手在视野内）
│
└─ 输出: train.pkl, val.pkl
   └─ 所有样本的双手都在视野内
   └─ 但可能有不同程度的遮挡（visibility各不相同）

                    ↓

Training
├─ CrossViewFusion
│  ├─ 读取 visibility 值
│  ├─ 与 visibility_threshold=0.25 比较
│  └─ visibility < 0.25: mask该视角的attention
│
└─ 模型学习处理遮挡情况
```

## 🔍 验证方法

### 预期结果：

运行预处理后：
- ✅ 应该有大量样本的visibility < 1.0（被部分遮挡）
- ✅ 应该有一些样本的valid=False（完全不在视野内）

运行split后（使用--filter_clean）：
- ✅ 所有样本的valid=True（双手在视野内）
- ✅ visibility值分布在0.0-1.0之间（不同程度的遮挡）
- ❌ 不应该有valid=False的样本

### 可视化检查：

```bash
# 检查原始PKL（预处理后）
python scripts/visualize_hand_visibility.py \
  --pkl_paths data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_equidistant_0123.pkl \
  --names "Original_RP" \
  --visualize

# 检查训练集（split后）
python scripts/visualize_hand_visibility.py \
  --pkl_paths data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl \
  --names "Train_Split" \
  --visualize
```

预期：
- 原始PKL：会有一些invalid samples（手不在视野内）
- 训练集：所有样本valid，但visibility值不同

## 🚀 重新运行流程

```bash
# 1. 重新运行预处理（计算visibility和valid）
bash scripts/dataset_preprocess/run_bedlam_dual_preprocess_cropped_equidistant.sh

# 2. 重新split（过滤valid=False的样本）
bash scripts/dataset_preprocess/run_dual_split_direct.sh

# 3. 验证结果
python scripts/visualize_hand_visibility.py \
  --pkl_paths \
    data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl \
  --names "Final_Train_Data" \
  --visualize \
  --num_visible 20 \
  --num_invisible 20

# 4. 重新训练
python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py
```

## 📝 关键概念对比

| 概念 | 定义 | 用途 | 阶段 |
|------|------|------|------|
| **valid** | 手是否在投影范围内（有有效关节） | 过滤完全看不到的样本 | Split |
| **visibility** | 可见关节的比例（0-1） | 训练时处理遮挡 | Training |
| **visibility_threshold** | 阈值（如0.25） | 决定是否mask attention | Training |

## ⚠️ 常见误区

❌ **错误理解1**: "valid=True表示完全可见，没有遮挡"
✅ **正确理解**: valid=True只表示在视野内，可能有遮挡（由visibility表示）

❌ **错误理解2**: "在split时应该过滤visibility < threshold的样本"
✅ **正确理解**: split时只过滤valid=False，visibility的threshold在训练时使用

❌ **错误理解3**: "visibility < 0.5就应该删除"
✅ **正确理解**: visibility是连续值，用于训练时的attention mask，不用于过滤

## ✅ 修复总结

修复了以下问题：
1. ✅ `compute_equidistant_hand_bbox()`: valid基于是否在视野内，而不是visibility阈值
2. ✅ `filter_clean_data()`: 过滤valid=False，而不是visibility < threshold
3. ✅ 可视化脚本: 修复HTML图片显示问题
4. ✅ 文档: 明确说明三个阶段的正确逻辑
