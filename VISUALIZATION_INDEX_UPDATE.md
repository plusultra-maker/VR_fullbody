# 可视化脚本更新说明 - Wholebody拼接与Index页面

## 📋 更新内容

### 1️⃣ 新增 Wholebody 拼接可视化（55个关节）

**功能描述：**
- 将 Body (25 joints) + Left Hand (15 joints) + Right Hand (15 joints) 拼接为完整的 Wholebody (55 joints)
- 自动将 wrist-local 的手部关节转换为 pelvis-centered 全局坐标
- 生成完整的3D交互式可视化，展示整个人体骨架（身体+双手）

**拼接逻辑：**
```python
def stitch_wholebody_joints(body_joints, left_hand_joints, right_hand_joints):
    """
    Args:
        body_joints: (25, 3) - pelvis-centered body joints
        left_hand_joints: (15, 3) - wrist-local left hand joints
        right_hand_joints: (15, 3) - wrist-local right hand joints
    
    Returns:
        wholebody_joints: (55, 3) - Body(25) + Left Hand(15) + Right Hand(15)
    """
    # 获取wrist的全局位置
    left_wrist_global = body_joints[20]   # left_wrist in body
    right_wrist_global = body_joints[21]  # right_wrist in body
    
    # 将hand joints从wrist-local转换为global（pelvis-centered）
    left_hand_global = left_hand_joints + left_wrist_global
    right_hand_global = right_hand_joints + right_wrist_global
    
    # 拼接: Body(25) + Left Hand(15) + Right Hand(15) = 55
    wholebody = concatenate([body_joints, left_hand_global, right_hand_global])
    
    return wholebody
```

**输出文件：**
- `sample_{sample_idx}_wholebody_stitched.html` - 完整的55关节3D可视化

### 2️⃣ 新增 Index.html 汇总页面

**功能描述：**
- 自动生成美观的网页索引，整合所有可视化结果
- 类似 `visualize_debug_samples.py` 的网页浏览体验
- 支持快速查看所有样本的预览和详细结果

**页面内容：**

1. **Summary 统计信息：**
   - Total Samples 数量
   - Body MPJPE 平均值 ± 标准差
   - Left Hand MPJPE 平均值 ± 标准差
   - Right Hand MPJPE 平均值 ± 标准差
   - **Wholebody MPJPE 平均值 ± 标准差**

2. **样本表格：**
   - **列1**: 样本序号 (#)
   - **列2**: Sample ID (唯一标识)
   - **列3**: 图片预览 (POV + 3rd person view)
   - **列4**: MPJPE误差值（带颜色编码）
     - 绿色: < 0.1mm (低误差)
     - 橙色: 0.1-1.0mm (中等误差)
     - 红色: > 1.0mm (高误差)
   - **列5**: 3D可视化链接
     - Body 链接
     - L.Hand 链接
     - R.Hand 链接
     - **Wholebody 链接** (加粗显示)

**样式特性：**
- 响应式设计，表格悬停高亮
- 图片点击可放大查看
- 链接在新标签页打开
- 专业的配色方案

## 📂 输出目录结构

```
visualizations/rp_fullseq_train_predictions_viz_with_index/
├── index.html                          # 🌐 主索引页面（在此打开）
├── images/                             # 📷 原始图片（POV + 3rd person）
│   ├── sample_xxx_images.png
│   └── ...
├── html/                               # 🎨 3D交互式可视化
│   ├── sample_xxx_body.html            # Body (25 joints)
│   ├── sample_xxx_left_hand.html       # Left Hand (15 joints)
│   ├── sample_xxx_right_hand.html      # Right Hand (15 joints)
│   ├── sample_xxx_wholebody_stitched.html  # ⭐ Wholebody (55 joints) ⭐
│   └── ...
└── smplx_params/                       # 💾 SMPLX参数 (NPZ格式)
    ├── sample_xxx_pred_smplx.npz
    ├── sample_xxx_gt_smplx.npz
    └── ...
```

## 🚀 使用方法

### 基础用法

```bash
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/rp_fullseq_predictions/val_predictions.pkl \
    --output-dir ./visualizations/output_viz \
    --samples 20
```

### 参数说明

- `--pkl`: 预测结果PKL文件路径
- `--output-dir`: 输出目录
- `--samples`: 随机采样数量（默认20）
- `--seed`: 随机种子（默认42）

### 查看结果

1. **浏览器打开索引页：**
   ```bash
   firefox visualizations/output_viz/index.html
   ```

2. **在index.html中：**
   - 查看统计摘要
   - 浏览图片预览
   - 点击3D链接查看交互式可视化
   - 点击 **Wholebody** 查看完整的55关节拼接结果

## 📊 可视化类型对比

| 类型 | 关节数 | 坐标系 | 用途 |
|------|--------|--------|------|
| **Body** | 25 | pelvis-centered | 身体骨架（不含手指） |
| **Left Hand** | 15 | wrist-local | 左手手指（相对手腕） |
| **Right Hand** | 15 | wrist-local | 右手手指（相对手腕） |
| **Wholebody Stitched** ⭐ | 55 | pelvis-centered | 完整人体（身体+双手拼接） |

## 🎯 示例输出

### 统计信息示例（10个样本）

```
📊 Summary
Total Samples: 10
Body MPJPE: 0.0316 ± 0.0120 mm
Left Hand MPJPE: 0.0121 ± 0.0052 mm
Right Hand MPJPE: 0.0121 ± 0.0052 mm
Wholebody MPJPE: 0.0790 ± 0.0316 mm  ⭐
```

### 文件数量

- 10个样本生成：
  - 10个图片文件（images/）
  - 40个HTML文件（html/）：
    - 10个 body.html
    - 10个 left_hand.html
    - 10个 right_hand.html
    - 10个 wholebody_stitched.html ⭐
  - 20个NPZ文件（smplx_params/）
  - 1个 index.html ⭐

## ✨ 关键改进

1. **完整人体可视化：** 不再需要分别查看body和hands，可直接查看完整的55关节
2. **便捷网页索引：** 无需在文件系统中查找，通过index.html快速浏览所有结果
3. **误差颜色编码：** 一眼识别高/低误差样本
4. **统计摘要：** 自动计算并展示整体性能指标

## 📝 技术细节

### Wholebody关节索引

```
索引 0-24:  Body joints (pelvis-centered)
索引 25-39: Left Hand joints (global, 从wrist-local转换而来)
索引 40-54: Right Hand joints (global, 从wrist-local转换而来)
```

### 骨架连接定义

- Body chains: 从pelvis到四肢、脊柱、头部
- Hand chains: 从wrist到每个手指（5根手指 × 3节 = 15关节）
- Wholebody chains = Body chains + Left Hand chains + Right Hand chains

## 🔗 相关文件

- 主脚本：[tools/visualize_val_predictions.py](tools/visualize_val_predictions.py)
- 参考实现：[scripts/dataset_preprocess/visualize_debug_samples.py](scripts/dataset_preprocess/visualize_debug_samples.py)
- 运行脚本：[test_for_output_full_sequence_npz.sh](test_for_output_full_sequence_npz.sh)

## 🎉 总结

此次更新实现了：
1. ✅ Wholebody (55 joints) 完整拼接可视化
2. ✅ 自动坐标系转换（wrist-local → pelvis-centered）
3. ✅ Index.html 网页索引（类似visualize_debug_samples.py）
4. ✅ 统计摘要与误差颜色编码
5. ✅ 美观的网页布局与交互体验

现在可以像浏览网页一样方便地查看所有预测结果！🚀
