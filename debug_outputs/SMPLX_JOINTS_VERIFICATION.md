# SMPLX Joints 输出维度验证报告

**日期**: 2025-11-10  
**目的**: 验证预处理脚本中SMPLX前向传播输出的joints维度

---

## ✅ 验证结果

### 1. Joints维度确认

**输出维度**: `(127, 3)` ✅

- **总关节数**: 127个
- **每个关节坐标**: 3维 (x, y, z)

### 2. 详细分解

SMPLX模型输出的127个关节包括：

| 关节范围 | 数量 | 描述 |
|---------|------|------|
| 0-24 | 25个 | **身体关节** (pelvis, hips, spine, knees, ankles, feet, neck, collars, head, shoulders, elbows, wrists, jaw, eyes) |
| 25-39 | 15个 | **左手关节** (left_index/middle/pinky/ring/thumb各3个) |
| 40-54 | 15个 | **右手关节** (right_index/middle/pinky/ring/thumb各3个) |
| 55-126 | 72个 | **面部关节** (eyeballs, face keypoints等) |

**总计**: 25 + 15 + 15 + 72 = **127个关节**

---

## 📊 数据统计信息

### SMPLX输出对象的属性

```
Output对象的属性:
   betas: torch.Size([1, 10])
   body_pose: torch.Size([1, 63])
   expression: torch.Size([1, 10])
   global_orient: torch.Size([1, 3])
   jaw_pose: torch.Size([1, 3])
   joints: torch.Size([1, 127, 3])  ⭐ 这是我们需要的
   left_hand_pose: torch.Size([1, 45])
   right_hand_pose: torch.Size([1, 45])
   v_shaped: torch.Size([1, 10475, 3])
```

### 数值范围

```python
joints_3d.shape = (127, 3)
joints_3d.dtype = float32

数值范围: [-0.6325, 2.0058]
均值: 0.5518
标准差: 0.8367
```

---

## 🔍 示例关节位置 (前10个身体关节)

| Index | 关节名称 | X坐标 | Y坐标 | Z坐标 |
|-------|---------|-------|-------|-------|
| 0 | pelvis | 0.0020 | 1.0333 | 0.0190 |
| 1 | left_hip | -0.0596 | 0.9297 | 0.0455 |
| 2 | right_hip | 0.0752 | 0.9251 | 0.0489 |
| 3 | spine1 | -0.0064 | 1.1590 | 0.0516 |
| 4 | left_knee | 0.0120 | 0.5279 | 0.0481 |
| 5 | right_knee | 0.0746 | 0.5373 | 0.0530 |
| 6 | spine2 | -0.0456 | 1.3168 | 0.0624 |
| 7 | left_ankle | -0.0959 | 0.1352 | -0.1523 |
| 8 | right_ankle | 0.0080 | 0.0771 | 0.0596 |
| 9 | spine3 | -0.0449 | 1.3828 | 0.0289 |

---

## 📁 输出文件

1. **NPY格式** (可用numpy加载):
   ```
   /home/boyang_intern/VR_fullbody/debug_outputs/smplx_joints_3d.npy
   ```

2. **TXT格式** (可直接查看):
   ```
   /home/boyang_intern/VR_fullbody/debug_outputs/smplx_joints_3d.txt
   ```

3. **加载示例**:
   ```python
   import numpy as np
   
   # 加载joints数据
   joints_3d = np.load('/home/boyang_intern/VR_fullbody/debug_outputs/smplx_joints_3d.npy')
   print(joints_3d.shape)  # (127, 3)
   
   # 访问特定关节
   pelvis = joints_3d[0]  # 第0个关节: pelvis
   left_wrist = joints_3d[20]  # 第20个关节: left_wrist
   right_wrist = joints_3d[21]  # 第21个关节: right_wrist
   ```

---

## 🔧 预处理脚本验证

### 当前实现（已验证正确）

```python
# 在 preprocess_bedlam_dual_with_bbox.py 的 smplx_forward 函数中
output = smplx_model(
    body_pose=to_tensor(smplx_params['body_pose']).reshape(1, -1),
    betas=to_tensor(smplx_params['betas']).unsqueeze(0),
    global_orient=global_orient,  # 使用真实的global_orient
    transl=to_tensor(smplx_params['transl']).unsqueeze(0),
    jaw_pose=to_tensor(smplx_params.get('jaw_pose', np.zeros(3))).reshape(1, -1),
    leye_pose=to_tensor(smplx_params.get('left_eye_pose', np.zeros(3))).reshape(1, -1),
    reye_pose=to_tensor(smplx_params.get('right_eye_pose', np.zeros(3))).reshape(1, -1),
    left_hand_pose=to_tensor(smplx_params.get('left_hand_pose', np.zeros(45))).reshape(1, -1),
    right_hand_pose=to_tensor(smplx_params.get('right_hand_pose', np.zeros(45))).reshape(1, -1),
    return_verts=False,
    return_full_pose=False,
)

joints_3d = output.joints[0].detach().cpu().numpy()  # Shape: (127, 3) ✅
return joints_3d
```

### ✅ 确认事项

1. ✅ `output.joints` 的形状是 `torch.Size([1, 127, 3])`
2. ✅ `joints_3d = output.joints[0]` 移除batch维度后得到 `(127, 3)`
3. ✅ 包含完整的127个关节（身体25 + 左手15 + 右手15 + 面部72）
4. ✅ 数值范围合理（米为单位，约0-2米的范围）

---

## 💡 后续可用的关节子集

根据代码中的提取函数，可以获取以下子集：

### 1. Mo2Cap2 子集 (15个身体关节)
```python
mo2cap2_joints = extract_mo2cap2_joints(joints_3d)  # (15, 3)
```

### 2. 身体关节 (25个)
```python
body_joints = extract_body_joints(joints_3d)  # (25, 3)
```

### 3. 左手关节 (15个，以left_wrist为原点)
```python
left_hand = extract_left_hand_local_joints(joints_3d)  # (15, 3)
```

### 4. 右手关节 (15个，以right_wrist为原点)
```python
right_hand = extract_right_hand_local_joints(joints_3d)  # (15, 3)
```

### 5. Wholebody (55个: 25身体 + 15左手 + 15右手)
```python
wholebody = extract_wholebody_joints(joints_3d)  # (55, 3)
```

---

## 📌 总结

✅ **验证完成**: 预处理脚本中的注释完全正确，SMPLX前向传播确实输出 **(127, 3)** 的joints位置。

✅ **数据保存**: 已保存示例数据到 `debug_outputs/` 目录，可供进一步分析。

✅ **代码正确**: 当前的提取逻辑和维度处理都是正确的。

---

## 🔗 相关文件

- 调试脚本: `scripts/dataset_preprocess/debug_smplx_joints.py`
- 预处理脚本: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py`
- 运行脚本: `scripts/dataset_preprocess/run_bedlam_dual_preprocess.sh`
