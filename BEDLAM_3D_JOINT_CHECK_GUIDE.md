# BEDLAM 3D Joint 数据检查指南

## 📋 概述

本指南说明如何检查预处理的PKL文件中的3D关节点数据是否正确，以排除训练效果不佳是否由数据问题引起。

## 🔍 检查方法

### 方法1: 打印3D关节点坐标

**脚本**: `scripts/visualization_script/visualize_pkl_3d_joints.py`

**功能**:
- 从PKL文件加载样本
- 打印详细的3D关节点坐标
- 显示统计信息（min, max, mean, std）
- 可视化3D骨架结构

**使用方法**:

```bash
# 只打印坐标，不生成图像
python scripts/visualization_script/visualize_pkl_3d_joints.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --num_samples 5 \
    --print_only

# 打印坐标并生成3D可视化
python scripts/visualization_script/visualize_pkl_3d_joints.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --sample_indices 0 100 500 1000 \
    --output_dir visualizations/pkl_check_train \
    --joint_type mo2cap2_local_joints
```

**输出示例**:
```
Sample #0
📷 Image Path: seq_000000_frame_0002_ego.png

🦴 Available joint keys: ['renderpeople_local_joints', 'mo2cap2_local_joints']

  mo2cap2_local_joints:
    Shape: (15, 3)
    Data type: float32
    Min: -0.4034, Max: 1.4115
    Mean: 0.2801, Std: 0.4757

    First 5 joints (x, y, z):
      Joint  0: [  0.0008,   0.8272,   0.0120]  # pelvis
      Joint  1: [ -0.0763,   0.7384,   0.0044]  # left_hip
      Joint  2: [  0.0785,   0.7342,   0.0246]  # right_hip
      Joint  3: [  0.0012,   0.9265,   0.0464]  # spine1
      Joint  4: [ -0.0502,   0.4025,  -0.0089]  # left_knee
```

### 方法2: 对比3D关节点与实际图像

**脚本**: `scripts/visualization_script/compare_3d_joints_with_image.py`

**功能**:
- 加载图像和对应的3D关节点
- 使用鱼眼相机模型投影到2D
- 在图像上绘制投影的骨架
- 并排显示：原图 vs 带投影的图
- 生成3D骨架可视化

**使用方法**:

```bash
python scripts/visualization_script/compare_3d_joints_with_image.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --img_prefix data/my_bedlam_ego/images \
    --camera_param mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json \
    --sample_indices 0 100 500 \
    --output_dir visualizations/3d_joint_check
```

**输出文件**:
- `sample_XXXX_comparison.png` - 原图 + 带2D投影骨架的图像对比
- `sample_XXXX_3d_skeleton.png` - 3D骨架可视化（带关节编号和名称）

## ✅ 数据检查清单

### 1. 3D坐标范围检查

**期望值**:
- X, Y, Z坐标应该在 **-2 到 2 米** 范围内
- 大多数关节应该在 **0 到 1.5 米** 范围内（人体高度约1.7米）

**检查示例**:
```
Sample #0:
  Range: X=[-0.403, 0.092], Y=[0.058, 1.411], Z=[-0.074, 0.129]  ✅ 正常
  
Sample #10430:
  Range: X=[-0.086, 1.738], Y=[0.373, 0.391], Z=[-0.016, 0.139]  ⚠️ Y范围异常（0.37-0.39太小）
```

**问题信号**:
- ❌ X或Y坐标超过 ±5 米
- ❌ Z坐标超过 ±3 米
- ❌ 所有坐标都非常接近0（可能未正确计算）

### 2. Pelvis位置检查

**期望值**:
- **pelvis (joint 0)** 应该接近坐标系原点
- 通常在 **Y ≈ 0.8-1.0 米**（站立姿态）或 **Y ≈ 0.2-0.5 米**（坐姿/蹲姿）

**检查示例**:
```
Sample #0:
  Joint 0 (pelvis): [0.001, 0.827, 0.012]  ✅ 接近原点，Y=0.827合理

Sample #500:
  Joint 0 (pelvis): [-0.019, 0.243, -0.062]  ✅ 接近原点，Y=0.243（可能是坐姿）
```

**问题信号**:
- ❌ pelvis的X或Z坐标 > 0.5 米（应该接近0）
- ❌ pelvis的Y坐标 < 0 或 > 2 米

### 3. 关节顺序和连接性检查

**Mo2Cap2关节顺序** (15个关节):
```
0: pelvis           - 骨盆（中心点）
1: left_hip         - 左髋
2: right_hip        - 右髋
3: spine1           - 脊柱1
4: left_knee        - 左膝
5: right_knee       - 右膝
6: spine2           - 脊柱2
7: left_ankle       - 左踝
8: right_ankle      - 右踝
9: spine3           - 脊柱3
10: left_foot       - 左脚
11: right_foot      - 右脚
12: neck            - 颈部
13: left_collar     - 左锁骨
14: right_collar    - 右锁骨
```

**期望关系**:
- left_hip 和 right_hip 应该在pelvis两侧（X坐标一正一负）
- spine关节应该在pelvis上方（Y坐标递增）
- knee应该在hip下方
- ankle应该在knee下方

**检查示例**:
```
Sample #0:
  0 pelvis:     [ 0.001,  0.827,  0.012]
  1 left_hip:   [-0.076,  0.738,  0.004]  ✅ X < 0 (左侧), Y < pelvis
  2 right_hip:  [ 0.079,  0.734,  0.025]  ✅ X > 0 (右侧), Y < pelvis
  3 spine1:     [ 0.001,  0.927,  0.046]  ✅ Y > pelvis (在上方)
  4 left_knee:  [-0.050,  0.402, -0.009]  ✅ Y < left_hip (在下方)
```

### 4. 2D投影对齐检查

**期望结果**:
- 2D投影的骨架应该与图像中的人体大致对齐
- 关节点应该落在对应的身体部位附近

**检查方法**:
1. 打开 `sample_XXXX_comparison.png`
2. 对比左右两图（原图 vs 带骨架投影）
3. 检查关键关节点是否对齐：
   - pelvis: 应该在躯干中心偏下
   - hips: 应该在臀部附近
   - knees: 应该在膝盖位置
   - neck: 应该在脖子附近

**问题信号**:
- ❌ 投影点完全不在人体上
- ❌ 骨架方向错误（例如：上下颠倒）
- ❌ 骨架尺寸不合理（太大或太小）
- ❌ 大量关节点投影到图像外（标记为-1）

### 5. 3D骨架结构检查

**检查方法**:
1. 打开 `sample_XXXX_3d_skeleton.png`
2. 查看3D骨架的整体形态

**期望结果**:
- 应该能看出人体的基本形态（头、躯干、四肢）
- 骨架连接应该符合人体解剖学
- 关节之间的距离应该合理（不会有异常长的骨骼）

**问题信号**:
- ❌ 骨架完全扭曲或折叠
- ❌ 关节点聚集在一起（可能所有点都是0）
- ❌ 骨架方向异常（例如：躺倒而非站立/坐姿）

## 🔧 常见问题诊断

### 问题1: 训练loss不下降

**可能原因**:
1. **3D关节点坐标系不对**: 检查pelvis是否接近原点
2. **关节点顺序错误**: 检查Mo2Cap2关节映射是否正确
3. **单位不对**: 检查是否使用米为单位（不是毫米或厘米）
4. **GT数据有噪声**: 检查多个样本，看是否都合理

**排查步骤**:
```bash
# 1. 检查多个样本的坐标范围
python scripts/visualization_script/visualize_pkl_3d_joints.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --num_samples 20 \
    --print_only | grep "Range:"

# 2. 可视化多个样本
python scripts/visualization_script/compare_3d_joints_with_image.py \
    --pkl data/my_bedlam_ego/annotations/train.pkl \
    --img_prefix data/my_bedlam_ego/images \
    --sample_indices 0 10 50 100 500 1000 5000 \
    --output_dir visualizations/data_check_many

# 3. 检查预测值和GT的差异
# 从训练日志查看MPJPE的数值
tail -100 work_dirs/bedlam_baseline/*.log | grep "mpjpe:"
```

### 问题2: 2D投影不对齐

**可能原因**:
1. **相机参数不正确**: fisheye.calibration_01_12.json可能不匹配BEDLAM的相机
2. **坐标系不一致**: 3D关节点的坐标系可能与相机坐标系不同
3. **预处理时的变换错误**: 检查preprocess_bedlam_dual_data.py中的变换

**解决方案**:
- 如果只是训练3D pose（不用2D loss），2D投影不对齐不影响训练
- 如果需要2D监督，需要重新检查坐标系变换

### 问题3: 部分关节点无效（-1）

**原因**:
- 关节点在相机后方（Z <= 0）
- 这在鱼眼相机中很常见（视野非常大，身体某些部位可能在背后）

**是否影响训练**:
- ✅ **不影响**: 训练时使用3D坐标，不依赖2D投影
- ⚠️ 如果使用2D loss，需要检查 `keypoints_3d_visible` 标记

## 📊 初步检查结果

**日期**: 2025-10-22
**检查样本**: train.pkl中的样本 #0, #100, #500

### 样本 #0
```
Range: X=[-0.403, 0.092], Y=[0.058, 1.411], Z=[-0.074, 0.129]
Pelvis: [0.001, 0.827, 0.012]
Valid 2D projections: 12/15
```
**评估**: ✅ 坐标范围正常，pelvis位置合理

### 样本 #100
```
Range: X=[-0.459, 0.095], Y=[0.064, 1.477], Z=[-0.180, 0.152]
Pelvis: [0.009, 0.883, -0.003]
Valid 2D projections: 10/15
```
**评估**: ✅ 坐标范围正常，pelvis位置合理

### 样本 #500
```
Range: X=[-0.087, 0.602], Y=[0.138, 0.425], Z=[-0.632, 0.637]
Pelvis: [-0.019, 0.243, -0.062]
Valid 2D projections: 6/15
```
**评估**: ✅ 坐标范围正常，pelvis低（可能是坐姿或蹲姿）

### 初步结论

**3D关节点数据质量**: ✅ **正常**
- 坐标范围在合理区间内（-0.6 到 1.5 米）
- pelvis位置接近原点
- 关节顺序和连接关系符合预期

**需进一步检查**:
1. 查看可视化图像，确认2D投影是否与实际人体对齐
2. 检查更多样本（特别是loss较高的样本）
3. 对比训练时的预测值与GT的差异

## 🔗 相关文件

- **数据可视化脚本**:
  - `scripts/visualization_script/visualize_pkl_3d_joints.py`
  - `scripts/visualization_script/compare_3d_joints_with_image.py`

- **预处理脚本**:
  - `scripts/dataset_preprocess/preprocess_bedlam_dual_data.py`

- **数据集类**:
  - `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`

- **训练配置**:
  - `configs/egofullbody/my_bedlam_ego_baseline.py`
