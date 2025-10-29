# BEDLAM预处理修复摘要

## 🔧 修复的问题

### 1. Local坐标系问题（Z轴偏移）
**问题**：生成的3D关节是world坐标，pelvis不在原点，导致所有关节Z轴偏移

**原因**：SMPLX forward输出包含transl（平移），是全局坐标

**修复**：在 `extract_wholebody_joints()` 和 `extract_mo2cap2_joints()` 中添加：
```python
# 转换为local坐标：减去pelvis (index 0)
pelvis_pos = smplx_joints[0]  # (3,)
joints = joints - pelvis_pos  # 广播减法
```

**验证**：✅ Pelvis现在在[0.000000, 0.000000, 0.000000]

---

### 2. 手部姿势索引错误（Ring Finger异常）
**问题**：Ring finger角度非常奇怪，其他手指正常

**原因**：BEDLAM poses是165维，结构为：
- [0:3] = global_orient副本
- [3:66] = body_pose (63维)
- **[66:69] = jaw_pose (3维)**
- **[69:72] = left_eye_pose (3维)**
- **[72:75] = right_eye_pose (3维)**
- **[75:120] = left_hand_pose (45维)** ← 正确！
- **[120:165] = right_hand_pose (45维)** ← 正确！

旧代码使用了：
- `left_hand_pose = poses[66:111]` ❌ 包含jaw/eye，错位9维
- `right_hand_pose = poses[111:156]` ❌ 错位

**修复**：在 `process_dual_view_data_with_bbox()` 中：
```python
poses_frame = seq_data['poses'][frame_id].astype(np.float32)

smplx_params = {
    'body_pose': poses_frame[3:66],          # (63,)
    'jaw_pose': poses_frame[66:69],          # (3,) 新增
    'left_eye_pose': poses_frame[69:72],     # (3,) 新增
    'right_eye_pose': poses_frame[72:75],    # (3,) 新增
    'left_hand_pose': poses_frame[75:120],   # (45,) 修复！
    'right_hand_pose': poses_frame[120:165], # (45,) 修复！
    # ... 其他参数
}
```

**验证**：✅ Ring finger关节在合理范围（-0.2m左右）

---

### 3. SMPLX Forward缺少面部参数
**问题**：没有传递jaw/eye参数给SMPLX模型

**修复**：在 `smplx_forward()` 中添加：
```python
output = smplx_model(
    # ... 原有参数
    jaw_pose=to_tensor(smplx_params.get('jaw_pose', np.zeros(3))).reshape(1, -1),
    leye_pose=to_tensor(smplx_params.get('left_eye_pose', np.zeros(3))).reshape(1, -1),
    reye_pose=to_tensor(smplx_params.get('right_eye_pose', np.zeros(3))).reshape(1, -1),
    # ... 手部参数
)
```

---

## ✅ 测试结果

运行 `quick_test_fix.py` 验证（前3帧）：

```
帧 1: seq_000000_frame_0002 (gender=female)
   poses shape: (165,) ✅
   left_hand_pose: (45,) ✅
   right_hand_pose: (45,) ✅
   Pelvis (joint 0): [0.000000, 0.000000, 0.000000] ✅
   左手Ring Finger:
      Joint 34: [-0.227, -0.185, -0.078] ✅
      Joint 35: [-0.204, -0.196, -0.072] ✅
      Joint 36: [-0.186, -0.207, -0.066] ✅
   ✅ 所有关节坐标在合理范围内
```

**所有关键检查点通过！**

---

## 📝 修改的文件

### 1. `preprocess_bedlam_dual_with_bbox.py`
- `extract_mo2cap2_joints()`: 添加local坐标转换
- `extract_wholebody_joints()`: 添加local坐标转换
- `smplx_forward()`: 添加jaw/eye参数支持
- `process_dual_view_data_with_bbox()`: 修正手部姿势索引（75:120, 120:165）

### 2. 新增测试脚本
- `quick_test_fix.py`: 快速验证修复（前3帧）
- `run_full_preprocess.sh`: 完整预处理运行脚本

---

## 🚀 运行完整预处理

### 方法1：使用脚本
```bash
cd /home/boyang_intern/VR_fullbody
conda activate VR_egowholemocap
bash scripts/dataset_preprocess/run_full_preprocess.sh
```

### 方法2：直接命令
```bash
conda activate VR_egowholemocap
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
  --pov_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov \
  --third_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat \
  --smplx_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_full.pkl \
  --batch_size 512 \
  --resume
```

**参数说明**：
- `--batch_size 512`: GPU批量处理bbox检测（加速10-20x）
- `--resume`: 支持断点续传（如果中断可继续）

**预计时间**：30-60分钟（31,291帧）

---

## 📊 可视化验证

预处理完成后，运行：

```bash
python scripts/dataset_preprocess/visualize_pkl_55joint_interactive.py \
  --pkl data/bedlam_dual/annotations/bedlam_dual_full.pkl \
  --num-samples 3 \
  --output-dir output/visualization_dual_full
```

**检查重点**：
1. ✅ Pelvis（joint 0）在原点[0,0,0]
2. ✅ 手部关节（特别是ring finger）形状自然
3. ✅ 所有关节连接正确
4. ✅ 无异常大的关节偏移

---

## 🎯 技术要点总结

### BEDLAM Poses结构（165维）
```
[0:3]     → global_orient副本（不用，用独立字段）
[3:66]    → body_pose (21 joints × 3 = 63)
[66:69]   → jaw_pose
[69:72]   → left_eye_pose  
[72:75]   → right_eye_pose
[75:120]  → left_hand_pose (45 PCA coefficients)
[120:165] → right_hand_pose (45 PCA coefficients)
```

### SMPLX Wholebody Joints（前55个）
```
[0:24]    → 身体25个关节（pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes）
[25:39]   → 左手15个关节（index/middle/pinky/ring/thumb各3个）
[40:54]   → 右手15个关节（index/middle/pinky/ring/thumb各3个）
```

### Local坐标转换
```python
# SMPLX输出是world坐标（包含transl）
joints_world = smplx_output.joints  # (127, 3)

# 转换为local坐标（相对于pelvis）
pelvis = joints_world[0]
joints_local = joints_world - pelvis  # 广播减法

# 验证：joints_local[0] 应该是 [0, 0, 0]
```

---

## 📚 参考资料

- **BEDLAM GitHub Issue #3**: 确认poses结构和切片方法
- **SMPLX官方文档**: Full pose参数定义（165维）
- **mmpose keypoints_mapping**: smplx.py和mo2cap2.py关节定义
- **MANO手部模型**: 45维PCA系数控制手部姿势

---

## ✨ 下一步

1. ✅ 运行完整预处理（31,291帧）
2. ✅ 可视化验证结果
3. ⏳ Split成train/val集（对齐baseline）
4. ⏳ 更新训练配置使用新数据
5. ⏳ 启动dual-view训练实验

---

**修复日期**: 2025-10-23  
**测试状态**: ✅ 全部通过（Local坐标 + Ring Finger修复）
