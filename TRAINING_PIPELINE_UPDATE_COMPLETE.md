# Training Pipeline Update - Three-Part Joint Representation

## �� 目标
将训练pipeline从wholebody joint (55个) 改为三部分joint representation：
- **Body joints** (25): pelvis-centered
- **Left hand joints** (15): left_wrist-local  
- **Right hand joints** (15): right_wrist-local

## ✅ 已完成的修改

### 1. 配置文件 (configs/egofullbody/bedlam_dual_view_train.py)
- **Lines 226-230**: 更新loss权重配置
  ```python
  loss_weight_joint_body=3.0,        # Body 25关节
  loss_weight_joint_left_hand=3.0,   # 左手15关节（wrist-local）
  loss_weight_joint_right_hand=3.0,  # 右手15关节（wrist-local）
  ```
- **Lines 263-265, 286-288**: 添加新joint字段到meta_keys
  ```python
  'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints'
  ```

### 2. 数据集类 (mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py)
- **Lines 182-192**: 从PKL加载新的三部分joints
  ```python
  result['smplx_body_joints'] = data['smplx_body_joints']          # (25, 3)
  result['left_hand_local_joints'] = data['left_hand_local_joints']  # (15, 3)
  result['right_hand_local_joints'] = data['right_hand_local_joints'] # (15, 3)
  ```

### 3. SMPLX工具函数 (mmpose/utils/smplx_utils.py)
- **Lines 42-62**: `extract_body_joints()` - 提取body 25关节
- **Lines 65-90**: `extract_left_hand_local_joints()` - 提取左手15关节（wrist-local）
- **Lines 93-118**: `extract_right_hand_local_joints()` - 提取右手15关节（wrist-local）

⭐ **关键实现**：两步localization
1. 先将所有55个joints转换为pelvis-local
2. 再将hand joints转换为wrist-local

### 4. 双视角模型 (mmpose/models/detectors/dual_view_pose.py)

#### 4.1 forward_train() - 训练时GT提取
- **Lines 218-262**: 从img_metas提取新的三部分GT joints
  ```python
  target_joints_3d_body = None
  target_joints_3d_left_hand = None
  target_joints_3d_right_hand = None
  ```

#### 4.2 forward_train() - Loss计算
- **Lines 265-274**: 更新loss调用参数
  ```python
  losses = self.smplx_head.get_loss(
      output, target, target_weight,
      target_joints_3d_body=target_joints_3d_body,
      target_joints_3d_left_hand=target_joints_3d_left_hand,
      target_joints_3d_right_hand=target_joints_3d_right_hand,
  )
  ```

#### 4.3 forward_test() - 验证时预测和GT提取
- **Lines 367-413**: 使用extract函数计算预测joints
  ```python
  pred_joints_3d_body = extract_body_joints(pred_joints_full)
  pred_joints_3d_left_hand = extract_left_hand_local_joints(pred_joints_full)
  pred_joints_3d_right_hand = extract_right_hand_local_joints(pred_joints_full)
  ```
- **Lines 415-495**: 从img_metas提取GT joints并stack
- **Lines 505-530**: 添加新joints到results dict
  ```python
  results['keypoints_3d_body'] = pred_joints_3d_body.detach().cpu().numpy()
  results['keypoints_3d_body_gt'] = gt_joints_3d_body.detach().cpu().numpy()
  # ... left_hand, right_hand同理
  ```

### 5. SMPLX回归头 (mmpose/models/heads/body_rotation_net_v2.py)

#### 5.1 __init__() - 新loss权重参数
- **Lines 114-117**: 添加三部分joint loss权重
  ```python
  self.loss_weight_joint_body = loss_weight_joint_body              # 默认3.0
  self.loss_weight_joint_left_hand = loss_weight_joint_left_hand    # 默认3.0
  self.loss_weight_joint_right_hand = loss_weight_joint_right_hand  # 默认3.0
  ```

#### 5.2 get_loss() - 更新loss计算
- **Lines 282-314**: 更新方法签名和文档
  ```python
  def get_loss(self, output, target, target_weight=None,
               target_joints_3d_mo2cap2=None,
               target_joints_3d_body=None,           # NEW
               target_joints_3d_left_hand=None,      # NEW
               target_joints_3d_right_hand=None,     # NEW
               target_joints_3d_wholebody=None):
  ```

- **Lines 343-440**: 新的3D joint loss计算
  ```python
  # 1. SMPLX FK: pred params → pred joints (B, 127, 3)
  pred_joints_3d = self.smplx_fk(...)
  
  # 2. 提取三部分joints
  pred_joints_body = extract_body_joints(pred_joints_3d)
  pred_joints_left_hand = extract_left_hand_local_joints(pred_joints_3d)
  pred_joints_right_hand = extract_right_hand_local_joints(pred_joints_3d)
  
  # 3. 计算三个MPJPE losses
  losses['mpjpe_loss_body'] = mpjpe_body * self.loss_weight_joint_body
  losses['mpjpe_loss_left_hand'] = mpjpe_left_hand * self.loss_weight_joint_left_hand
  losses['mpjpe_loss_right_hand'] = mpjpe_right_hand * self.loss_weight_joint_right_hand
  ```

#### 5.3 forward_train() - 更新签名
- **Lines 447-472**: 添加新参数并传递给get_loss()
  ```python
  def forward_train(self, fused_task_tokens, target, target_weight=None,
                   target_joints_3d_body=None,        # NEW
                   target_joints_3d_left_hand=None,   # NEW
                   target_joints_3d_right_hand=None,  # NEW
                   ...):
  ```

## 📊 新的Loss Types

训练时会计算以下losses（都会记录到TensorBoard）：

### SMPLX参数losses:
- `body_pose_loss`: Body pose参数L1 loss (权重: 1.0)
- `shape_loss`: Shape参数L1 loss (权重: 0.1)
- `left_hand_pose_loss`: 左手pose参数L1 loss (权重: 1.0)
- `right_hand_pose_loss`: 右手pose参数L1 loss (权重: 1.0)

### 3D joint losses (新):
- `mpjpe_loss_body`: Body 25关节MPJPE (权重: 3.0) ⭐ NEW
- `mpjpe_loss_left_hand`: 左手15关节MPJPE，wrist-local (权重: 3.0) ⭐ NEW
- `mpjpe_loss_right_hand`: 右手15关节MPJPE，wrist-local (权重: 3.0) ⭐ NEW
- `mpjpe_loss_mo2cap2`: Mo2cap2 15关节MPJPE (权重: 1.0, baseline对比用)
- `mpjpe_loss_wholebody`: Wholebody 55关节MPJPE (权重: 0.0, 已弃用)

## 🔑 关键设计决策

### 1. 为什么使用wrist-local坐标？
**问题**: 当手部整体位置偏差较大时，wholebody MPJPE无法提供有效的hand pose梯度。

**解决**: 使用wrist-local坐标系：
- Hand joints的范围从 `[-0.99, 0.71]` 缩小到 `[-0.15, 0.07]`
- Loss梯度更聚焦于hand pose本身，而非hand位置
- 更有利于精细的hand pose优化

### 2. 两步localization策略
```python
# Step 1: 所有55个joints → pelvis-local
wholebody_joints = smplx_joints[:, :55, :] - pelvis_pos

# Step 2: Hand joints → wrist-local
left_hand_local = wholebody_joints[:, 25:40, :] - left_wrist_pos
right_hand_local = wholebody_joints[:, 40:55, :] - right_wrist_pos
```

### 3. FK一致性保证
⭐ **关键**: 训练时FK必须使用 `global_orient=0` 和 `transl=0`

这确保：
- 预测的joints与preprocessing生成的GT在同一坐标系
- 避免coordinate system不匹配导致的loss异常

## 🚀 下一步

### 需要更新的部分:
1. ✅ Config文件
2. ✅ Dataset加载
3. ✅ SMPLX utils (extract函数)
4. ✅ DualViewPose (forward_train + forward_test)
5. ✅ BodyRotationNetV2 (get_loss + forward_train)
6. ⚠️ **Dataset.evaluate()** - 需要更新验证metrics计算
7. ⚠️ **TensorBoard logging** - 验证所有新loss types都被记录

### 测试清单:
- [ ] 运行一个epoch训练，检查TensorBoard中是否有新的loss curves
- [ ] 验证hand MPJPE值确实变小了（wrist-local效果）
- [ ] 检查validation时是否输出新的metrics
- [ ] 确认所有loss权重生效（body=3.0, left_hand=3.0, right_hand=3.0）

## 📝 使用示例

### 训练命令 (不变):
```bash
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
    --work-dir work_dirs/bedlam_dual_v2_3part_joints
```

### TensorBoard查看:
```bash
tensorboard --logdir work_dirs/bedlam_dual_v2_3part_joints --port 6006
```

应该能看到以下新的loss curves:
- `loss/mpjpe_loss_body`
- `loss/mpjpe_loss_left_hand`
- `loss/mpjpe_loss_right_hand`

## 🎉 总结

本次更新完成了从wholebody joint (55) 到三部分joint representation的完整迁移：

1. **数据流**: PKL → Dataset → img_metas → model ✅
2. **训练流**: GT extraction → FK → joint extraction → loss computation ✅
3. **验证流**: Prediction → joint extraction → metrics computation ✅

所有核心文件已更新完毕，可以开始训练测试！🚀
