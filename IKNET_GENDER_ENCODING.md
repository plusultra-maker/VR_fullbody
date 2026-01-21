# IKNet Gender Encoding Integration

## 概述

基于性别FK差异测试结果（平均差异56.66mm，最大差异193.46mm），我们在IKNet中集成了gender信息，使网络能够根据性别信息更准确地预测SMPLX旋转参数。

## 测试结果

运行 `scripts/dataset_preprocess/test_gender_fk_difference.py` 的测试显示：

- **平均关节位置差异**: 56.66 mm ± 29.22 mm
- **最大关节位置差异**: 193.46 mm
- **各轴向差异**:
  - Y轴（高度）: 42.46 mm - 最大差异
  - X轴（左右）: 23.36 mm
  - Z轴（前后）: 7.83 mm

**结论**: 性别对FK结果影响显著，必须在训练中使用正确的性别模型。

## 实现方案

### 1. Gender编码方式

使用**one-hot编码**：
- Male: `[1.0, 0.0]`
- Female: `[0.0, 1.0]`
- Neutral (推理时默认): `[0.5, 0.5]`

### 2. 输入维度变化

#### 训练时 (train_iknet.py)

| 输入类型 | 原始维度 | 新维度 | 组成 |
|---------|---------|--------|------|
| Body | 97 | **99** | Shape(10) + Joints(29×3) + Gender(2) |
| Left Hand | 58 | **60** | Shape(10) + Joints(16×3) + Gender(2) |
| Right Hand | 58 | **60** | Shape(10) + Joints(16×3) + Gender(2) |

#### 推理时 (body_joint_net_with_IKNet.py)

推理时如果没有gender信息，使用**neutral编码** `[0.5, 0.5]`，这代表male和female的中间状态。

### 3. 修改的文件

#### A. `scripts/train_iknet.py`

1. **CONFIG更新**:
   ```python
   'gender_dim': 2,  # Gender encoding dimension
   ```

2. **Dataset.__getitem__更新**:
   ```python
   # Gender One-Hot Encoding
   if gender == 'male':
       gender_encoding = np.array([1.0, 0.0], dtype=np.float32)
   else:  # female
       gender_encoding = np.array([0.0, 1.0], dtype=np.float32)
   
   # Concatenate gender to inputs
   input_body = np.concatenate([betas, body_joints.flatten(), gender_encoding])
   input_lhand = np.concatenate([betas, lhand_joints.flatten(), gender_encoding])
   input_rhand = np.concatenate([betas, rhand_joints.flatten(), gender_encoding])
   ```

3. **IKNet模型更新**:
   ```python
   self.body_mlp = MLP(
       input_dim=10 + config['num_body_joints'] * 3 + config['gender_dim'],  # 99
       output_dim=6 + 21 * 6,  # 132
       ...
   )
   ```

#### B. `mmpose/models/heads/body_joint_net_with_IKNet.py`

1. **IKNet类更新**:
   ```python
   # Get gender_dim from config, default to 0 for backward compatibility
   gender_dim = config.get('gender_dim', 0)
   
   self.body_mlp = MLP(
       input_dim=10 + config['num_body_joints'] * 3 + gender_dim,
       ...
   )
   ```

2. **prepare_iknet_input函数更新**:
   ```python
   def prepare_iknet_input(self, shape, body_joints, left_hand_joints, right_hand_joints, gender=None):
       # Gender encoding: Use neutral [0.5, 0.5] if not provided
       if gender is None:
           gender = torch.full((batch_size, 2), 0.5, dtype=torch.float32, device=device)
       
       # Concatenate gender to all inputs
       input_body = torch.cat([shape, body_joints_flat, gender], dim=1)  # (B, 99)
       input_lhand = torch.cat([shape, l_combined_flat, gender], dim=1)  # (B, 60)
       input_rhand = torch.cat([shape, r_combined_flat, gender], dim=1)  # (B, 60)
   ```

3. **IKNet配置更新**:
   ```python
   ik_config = {
       'hidden_dim': 512,
       'num_layers': 3,
       'num_body_joints': 29,
       'num_hand_joints': 16,
       'gender_dim': 2,  # Added
   }
   ```

## 使用说明

### 训练IKNet

```bash
cd /home/boyang_intern/VR_fullbody
python scripts/train_iknet.py
```

训练脚本会自动从NPZ文件路径中识别gender（包含'male'或'female'），并将对应的one-hot编码加入输入。

### 在主模型中使用

在推理时，`prepare_iknet_input`会自动使用neutral编码`[0.5, 0.5]`，如果将来数据集中包含gender信息，可以通过以下方式传入：

```python
# 如果有gender信息
gender = torch.tensor([[1.0, 0.0]], device=device)  # Male
# gender = torch.tensor([[0.0, 1.0]], device=device)  # Female

input_body, input_lhand, input_rhand = self.prepare_iknet_input(
    shape, body_joints, left_hand_joints, right_hand_joints, gender=gender
)
```

## 向后兼容性

- 旧的IKNet checkpoint（不包含gender）：使用`config.get('gender_dim', 0)`确保兼容
- 推理时无gender信息：自动使用neutral编码`[0.5, 0.5]`

## 验证测试

运行测试脚本验证实现：

```bash
python scripts/test_iknet_gender.py
```

预期输出：
- 所有输入/输出维度正确
- Male/Female/Neutral编码产生不同的输出（训练后差异会更明显）

## 预期效果

加入gender信息后，IKNet应该能够：

1. **更准确的预测**: 根据gender调整骨骼比例的预测
2. **更好的泛化**: 在male和female数据上都能很好工作
3. **减少误差**: 特别是在高度（Y轴）方向上的误差应该减少

## 未来改进

如果需要进一步提升：

1. **数据集标注**: 在数据预处理时记录每个样本的gender
2. **Gender预测**: 添加一个gender分类头，从shape参数预测gender
3. **混合模型**: 使用gender-specific的模型集成

## 文件清单

修改的文件：
- ✅ `scripts/train_iknet.py` - IKNet训练脚本
- ✅ `mmpose/models/heads/body_joint_net_with_IKNet.py` - 主模型中的IKNet集成

新增文件：
- ✅ `scripts/test_iknet_gender.py` - Gender编码测试脚本
- ✅ `scripts/dataset_preprocess/test_gender_fk_difference.py` - Gender FK差异测试
- ✅ `scripts/dataset_preprocess/run_test_gender_fk.sh` - 运行FK差异测试
- ✅ `IKNET_GENDER_ENCODING.md` - 本文档
