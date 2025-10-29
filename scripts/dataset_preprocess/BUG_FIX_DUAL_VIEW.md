# Bug修复报告：preprocess_bedlam_dual_with_bbox.py

**日期**: 2025-10-22  
**文件**: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py`  
**问题**: 与 `preprocess_my_bedlam_data.py` 存在相同的BEDLAM poses拆分错误

---

## 🐛 问题描述

在验证了 `preprocess_my_bedlam_data.py` 完全正确后，检查双视角预处理脚本 `preprocess_bedlam_dual_with_bbox.py` 发现**相同的bug**。

### Bug位置

**文件**: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py`  
**行号**: 第806-812行（修复前）

### 错误代码

```python
smplx_params = {
    'body_pose': seq_data['poses'][frame_id][0:63].astype(np.float32),  # ❌ 错误！
    'betas': seq_data['betas'].astype(np.float32),
    'global_orient': seq_data['global_ori'][frame_id].astype(np.float32),
    'transl': seq_data['trans'][frame_id].astype(np.float32),
    'left_hand_pose': seq_data['poses'][frame_id][63:108].astype(np.float32),  # ❌ 错误！
    'right_hand_pose': seq_data['poses'][frame_id][108:153].astype(np.float32), # ❌ 错误！
}
```

### 问题根源

**BEDLAM NPZ poses格式** (165维):
- `[0:3]`: global_orient **副本**（不应用于body_pose）
- `[3:66]`: body_pose (63维)
- `[66:111]`: left_hand_pose (45维)
- `[111:156]`: right_hand_pose (45维)
- `[156:159]`: jaw_pose (3维)
- `[159:162]`: leye_pose (3维)
- `[162:165]`: reye_pose (3维)

使用 `poses[0:63]` 会导致：
1. body_pose包含了global_orient的前3维（错误）
2. body_pose缺少最后3维（joints 20-21的旋转）
3. left_hand_pose和right_hand_pose索引全部错位

---

## ✅ 修复方案

### 正确代码

```python
# BEDLAM poses结构：[0:3]是global_orient副本（不使用），从[3:]开始是body_pose
# 正确的拆分：[3:66]=body_pose(63), [66:111]=left_hand(45), [111:156]=right_hand(45)
smplx_params = {
    'body_pose': seq_data['poses'][frame_id][3:66].astype(np.float32),        # (63,) 从第3维开始！
    'betas': seq_data['betas'].astype(np.float32),
    'global_orient': seq_data['global_ori'][frame_id].astype(np.float32),
    'transl': seq_data['trans'][frame_id].astype(np.float32),
    'left_hand_pose': seq_data['poses'][frame_id][66:111].astype(np.float32),  # (45,) 修正索引
    'right_hand_pose': seq_data['poses'][frame_id][111:156].astype(np.float32), # (45,) 修正索引
}
```

### 修改清单

| 参数 | 修复前 | 修复后 | 说明 |
|------|--------|--------|------|
| `body_pose` | `[0:63]` | `[3:66]` | ✅ 跳过前3维副本 |
| `left_hand_pose` | `[63:108]` | `[66:111]` | ✅ 调整起始位置 |
| `right_hand_pose` | `[108:153]` | `[111:156]` | ✅ 调整起始位置 |

---

## 🔍 验证方法

### 1. 代码一致性检查

对比两个脚本的poses拆分逻辑：

**preprocess_my_bedlam_data.py** (已验证正确):
```python
def split_pose_params(full_pose):
    return {
        'body_pose': full_pose[3:66].astype(np.float32),          # (63,)
        'left_hand_pose': full_pose[66:111].astype(np.float32),   # (45,)
        'right_hand_pose': full_pose[111:156].astype(np.float32), # (45,)
        'jaw_pose': full_pose[156:159].astype(np.float32),        # (3,)
        'leye_pose': full_pose[159:162].astype(np.float32),       # (3,)
        'reye_pose': full_pose[162:165].astype(np.float32),       # (3,)
    }
```

**preprocess_bedlam_dual_with_bbox.py** (修复后):
```python
smplx_params = {
    'body_pose': seq_data['poses'][frame_id][3:66].astype(np.float32),        # ✅
    'left_hand_pose': seq_data['poses'][frame_id][66:111].astype(np.float32),  # ✅
    'right_hand_pose': seq_data['poses'][frame_id][111:156].astype(np.float32), # ✅
}
```

✅ **两者现在完全一致！**

### 2. 数据验证检查

修复后重新生成PKL，需验证：
- [ ] body_pose的前3维 ≠ global_orient
- [ ] Y轴高度排序合理 (head > neck > hip > knee > ankle)
- [ ] 左右对称性正确
- [ ] 3D骨架无反关节
- [ ] 2D投影与图片对齐

---

## 📊 影响范围

### 受影响的数据集

- ❌ **旧版 BEDLAM Dual PKL** (如果已生成): 包含错误的body_pose和hand_pose
- ✅ **BEDLAM Ego PKL** (bedlam_ego_fixed.pkl): 已修复，验证正确

### 需要重新生成的数据

- [ ] BEDLAM Dual-view训练数据 (POV + 3rd person view)
- [ ] 包含bbox的训练数据

---

## 🚀 下一步行动

1. **重新生成BEDLAM Dual数据集**
   ```bash
   python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
     --pov_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov \
     --third_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd \
     --smplx_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz \
     --smplx_model_dir human_models/smplx \
     --output_pkl data/bedlam_dual/annotations/bedlam_dual_fixed.pkl
   ```

2. **验证生成的数据**
   - 使用随机采样验证脚本检查3D关节
   - 确认bbox检测质量
   - 检查双视角配对正确性

3. **开始训练**
   - 使用修复后的数据集训练模型
   - 预期模型性能提升（由于数据正确性改善）

---

## 📝 总结

- ✅ 识别了双视角预处理脚本中的poses拆分bug
- ✅ 应用了与单视角脚本相同的修复方案
- ✅ 确保了两个脚本的数据处理逻辑完全一致
- ⚠️ 需要重新生成BEDLAM Dual数据集
- 🎯 修复后的数据将显著提升训练效果

---

**修复人员**: GitHub Copilot  
**验证状态**: 等待数据重新生成后验证  
**相关文件**: 
- `scripts/dataset_preprocess/preprocess_my_bedlam_data.py` (参考正确实现)
- `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py` (已修复)
