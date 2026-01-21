# Crop版本投影修复和可视化测试指南

## 📋 修改总结

### 1. 投影逻辑修复 (Method B)

已将主版本的投影修复完全同步到crop版本 (`preprocess_bedlam_dual_with_bbox_with_dual_2D_crop.py`)：

#### 核心修改：

**1.1 `compute_hand_visibility` 函数更新 (lines 263-470)**
- 添加 `vertices_ego` 和 `joints_3d_ego` 参数用于Ego view单独数据
- 更新配置默认值：`sample_ratio=0.1`, `dist_thresh_2d=10.0`, `depth_thresh=0.08`
- **3rd view**: 直接使用世界坐标系数据（无需un-rotate）
- **Ego view**: 使用SMPLX坐标系下的单独数据

**1.2 Method B实现 (lines 2280-2380)**
```python
# 步骤1: 使用原始参数进行FK
smplx_params_for_fk = {
    'global_orient': global_orient_npz,  # 原始值
    'transl': transl_orig,               # 原始值
    ...
}
joints_3d_smplx, vertices_smplx = smplx_forward(model, smplx_params_for_fk, device)

# 步骤2: 应用世界变换
joints_3d_world = apply_world_transform(joints_3d_smplx, init_yaw, init_position)
vertices_world = apply_world_transform(vertices_smplx, init_yaw, init_position)
```

**1.3 3rd View 2D投影 (lines 2384-2410)**
- 直接使用 `joints_3d_world[:55]`（已在世界坐标系）
- 支持高分辨率投影：2560x1440（crop模式）或1280x720（标准模式）
- 自动转换到crop局部坐标

**1.4 Ego View 2D投影 (lines 2413-2460)**
- ⭐ 关键：使用raw SMPLX输出，完全不做世界变换
- 使用 `smplx_params_for_fk` 参数计算head rotation
- 使用 `joints_3d_smplx` 进行投影

**1.5 Hand Visibility计算 (lines 2580-2630)**
```python
compute_hand_visibility(
    vertices=vertices_world,        # 3rd view用世界坐标
    joints_3d=joints_3d_world,      # 3rd view用世界坐标
    vertices_ego=vertices_smplx,    # Ego view用SMPLX坐标
    joints_3d_ego=joints_3d_smplx,  # Ego view用SMPLX坐标
    ...
)
```

### 2. 可视化增强

**2.1 Hand Visibility显示**

更新 `visualize_debug_samples.py` 添加hand visibility列：

```html
<!-- 新增列显示 -->
<th>Hand Visibility</th>

<!-- 显示内容 -->
<b>3rd View:</b>
Left: 0.85 (绿色/高)
Right: 0.45 (橙色/中)

<b>Ego View:</b>
Left: 0.92 (绿色/高)
Right: 0.15 (红色/低)
```

颜色编码：
- 绿色 (vis-high): ≥0.7
- 橙色 (vis-med): 0.3-0.7
- 红色 (vis-low): <0.3

### 3. 测试脚本

#### 3.1 预处理测试脚本

**文件**: `run_test_200_samples_crop.sh`

处理200个随机样本（rp_full_seq_1000数据集）：
```bash
bash scripts/dataset_preprocess/run_test_200_samples_crop.sh
```

参数：
- `--num_samples 200`: 随机采样200个
- `--random_seed 42`: 固定随机种子（可复现）
- `--use_cropped_3rd`: 使用预裁剪的3rd view图像
- `--bbox_pkl_dir`: bbox pkl文件目录

输出：
- PKL文件: `data/bedlam_dual/annotations/bedlam_dual_rp_cropped_test_200_method_b.pkl`
- 包含完整的2D投影GT和hand visibility数据

#### 3.2 可视化脚本

**文件**: `run_visualize_test_200_crop.sh`

生成HTML可视化：
```bash
bash scripts/dataset_preprocess/run_visualize_test_200_crop.sh
```

输出：
- HTML索引: `data/bedlam_dual/vis_test_200_crop_method_b_final/index.html`
- 包含：
  - Ego/3rd view的2D投影可视化
  - Hand visibility信息（四个值）
  - 3D wholebody交互式可视化

## 🔍 验证清单

### 投影正确性验证

在可视化结果中检查：

**3rd View:**
1. ✅ 身体关节2D投影对齐
2. ✅ 大Yaw角度时无水平漂移
3. ✅ 手部关节投影正确
4. ✅ Crop坐标转换正确（如果使用cropped images）

**Ego View:**
1. ✅ 2D关节在fisheye图像中正确对齐
2. ✅ 头部附近的关节投影正确
3. ✅ 手部在视野内时投影正确

### Hand Visibility验证

检查visibility值是否合理：

**3rd View:**
- 手在bbox外时：visibility应该很低（接近0）
- 手在bbox内且无遮挡：visibility应该很高（>0.7）
- 手部分遮挡：visibility中等（0.3-0.7）

**Ego View:**
- 手在视野内且无遮挡：visibility应该很高
- 手在视野边缘或后方：visibility应该很低
- 对比3rd view，ego view的visibility可能不同（因为视角不同）

## 📂 文件清单

### 修改的文件
1. `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop.py` - 投影修复（Method B）
2. `visualize_debug_samples.py` - 添加hand visibility显示

### 新建的文件
1. `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_test.py` - 测试版本（支持随机采样）
2. `run_test_200_samples_crop.sh` - 预处理测试脚本
3. `run_visualize_test_200_crop.sh` - 可视化脚本

## 🚀 快速开始

```bash
# 1. 进入项目目录
cd /home/boyang_intern/VR_fullbody

# 2. 运行200样本测试预处理
bash scripts/dataset_preprocess/run_test_200_samples_crop.sh

# 3. 生成可视化
bash scripts/dataset_preprocess/run_visualize_test_200_crop.sh

# 4. 在浏览器中打开
# data/bedlam_dual/vis_test_200_crop_method_b_final/index.html
```

## 📊 预期结果

测试处理应该输出类似：

```
⭐ 随机采样模式: 从 XXXX 个样本中随机选择 200 个
   Random seed: 42
   ✅ 已随机采样 200 个样本

Processing frames: 100%|████████| 200/200
✅ 处理完成!

📊 统计信息:
   总帧数: 200
   跳过帧数: 0
   高质量bbox (≥0.8): XXX (XX.X%)
   包含2D GT的帧数: 200 / 200 (100.0%)
   平均可见关节数: XX.X / 55
```

可视化应该包含：
- 200个样本的图像
- 每个样本显示4个hand visibility值
- 颜色编码的visibility（绿/橙/红）
- 3D wholebody可视化链接

## 🔧 调试技巧

如果发现投影问题：

1. **检查坐标系**：确认3rd view使用world coords，ego view使用SMPLX coords
2. **检查变换顺序**：SMPLX → Unreal → Yaw → +InitPos
3. **检查visibility计算**：是否传入了正确的坐标系数据
4. **对比crop vs 非crop**：验证坐标转换是否正确

## 📝 注意事项

1. **Crop模式特点**：
   - 3rd view图像已预裁剪为256x256（或其他尺寸）
   - 2D投影先在2560x1440全图计算，然后转换到crop局部坐标
   - Bbox信息从pkl文件加载，不进行检测

2. **随机采样**：
   - 使用 `--random_seed 42` 确保结果可复现
   - 可以多次运行得到相同的200个样本
   - 修改seed可以测试不同的样本

3. **Hand Visibility**：
   - 值范围：0.0-1.0
   - 采样比例：10%的vertices
   - 遮挡判断：2D距离<10px且深度差>8cm

4. **性能**：
   - 200样本处理时间：约2-5分钟（取决于GPU）
   - 可视化生成：约1分钟
   - 总计：约3-6分钟

## ✅ 验证通过标准

投影修复被认为成功当：

1. ✅ 所有200个样本的2D投影都正确对齐
2. ✅ Hand visibility值分布合理（不是全0或全1）
3. ✅ Ego view和3rd view的visibility有差异（反映不同视角）
4. ✅ 大Yaw角度样本无水平漂移
5. ✅ Crop坐标转换正确（检查bbox边界附近的关节）

如果以上条件都满足，可以进行全量数据处理！
