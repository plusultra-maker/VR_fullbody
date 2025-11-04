# Bug Fix: SMPLXForwardKinematics.forward() 参数支持

## 🐛 问题描述

训练时出现错误：
```
Warning: Failed to compute 3D joint loss: forward() got an unexpected keyword argument 'left_hand_pose'
```

## 🔍 根本原因

`mmpose/utils/smplx_utils.py` 中的 `SMPLXForwardKinematics.forward()` 方法签名只接受：
```python
def forward(self, body_pose, global_orient, betas):
```

但在 `body_rotation_net_v2.py` 中调用时传入了 `left_hand_pose` 和 `right_hand_pose`：
```python
pred_joints_3d = self.smplx_fk(
    body_pose=...,
    global_orient=...,
    betas=...,
    left_hand_pose=...,      # ❌ 参数不支持
    right_hand_pose=...,     # ❌ 参数不支持
)
```

## ✅ 解决方案

更新 `SMPLXForwardKinematics.forward()` 方法签名以支持hand poses：

### 修改位置: `mmpose/utils/smplx_utils.py` Line 211

**修改前**:
```python
def forward(self, body_pose, global_orient, betas):
    """
    SMPLX前向传播（照搬preprocess_my_bedlam_data.py的实现）
    
    Args:
        body_pose (Tensor): Body pose parameters (B, 63)
        global_orient (Tensor): Global orientation (B, 3)
        betas (Tensor): Shape parameters (B, 10)
    
    Returns:
        joints_3d (Tensor): 3D joint positions (B, 127, 3)
    """
    if self.smplx_model is None:
        raise RuntimeError("SMPLX model not loaded!")
    
    batch_size = body_pose.shape[0]
    
    # 准备dummy hand poses
    left_hand_pose = torch.zeros(45, device=self.device)
    right_hand_pose = torch.zeros(45, device=self.device)
```

**修改后**:
```python
def forward(self, body_pose, global_orient, betas, left_hand_pose=None, right_hand_pose=None):
    """
    SMPLX前向传播（支持hand poses）
    
    Args:
        body_pose (Tensor): Body pose parameters (B, 63)
        global_orient (Tensor): Global orientation (B, 3)
        betas (Tensor): Shape parameters (B, 10)
        left_hand_pose (Tensor, optional): Left hand pose (B, 45). If None, uses zeros.
        right_hand_pose (Tensor, optional): Right hand pose (B, 45). If None, uses zeros.
    
    Returns:
        joints_3d (Tensor): 3D joint positions (B, 127, 3)
    """
    if self.smplx_model is None:
        raise RuntimeError("SMPLX model not loaded!")
    
    batch_size = body_pose.shape[0]
    device = body_pose.device
    
    # 如果没有提供hand poses，使用dummy zeros
    if left_hand_pose is None:
        left_hand_pose = torch.zeros(batch_size, 45, device=device)
    if right_hand_pose is None:
        right_hand_pose = torch.zeros(batch_size, 45, device=device)
```

### 修改位置: `mmpose/utils/smplx_utils.py` Line 237

**修改前**:
```python
for i in range(batch_size):
    # 准备单个样本的参数
    single_params = {
        'body_pose': body_pose[i:i+1],
        'global_orient': global_orient[i:i+1],
        'betas': betas[i:i+1],
        'transl': transl.unsqueeze(0),
        'left_hand_pose': left_hand_pose.unsqueeze(0),   # ❌ 错误：这是(45,)
        'right_hand_pose': right_hand_pose.unsqueeze(0), # ❌ 错误：这是(45,)
    }
```

**修改后**:
```python
for i in range(batch_size):
    # 准备单个样本的参数
    single_params = {
        'body_pose': body_pose[i:i+1],
        'global_orient': global_orient[i:i+1],
        'betas': betas[i:i+1],
        'transl': transl.unsqueeze(0),
        'left_hand_pose': left_hand_pose[i:i+1],   # ✅ 正确：从(B,45)取第i个
        'right_hand_pose': right_hand_pose[i:i+1], # ✅ 正确：从(B,45)取第i个
    }
```

## 🧪 验证测试

创建了 `test_3part_joint_loss.py` 进行端到端测试：

```bash
cd /home/boyang_intern/VR_fullbody
CUDA_VISIBLE_DEVICES=4 python test_3part_joint_loss.py
```

**测试结果**:
```
✅ SMPLX FK接受left_hand_pose和right_hand_pose参数
✅ 成功提取body (25), left_hand (15), right_hand (15) joints
✅ Hand joints范围缩小到~[-0.12, 0.11] (wrist-local)
✅ MPJPE计算正常
```

## 📊 关键改进

1. **向后兼容**: 参数设置为optional，默认值为None（使用zeros）
2. **Batch支持**: 正确处理batch dimension (B, 45)
3. **Hand pose精度**: 现在可以传入预测的hand poses，提高FK精度

## 🚀 影响范围

**修改文件**:
- ✅ `mmpose/utils/smplx_utils.py` (2处修改)

**受益模块**:
- `mmpose/models/heads/body_rotation_net_v2.py` - get_loss()方法
- `mmpose/models/detectors/dual_view_pose.py` - forward_test()方法

## ✅ 状态

- [x] Bug修复完成
- [x] 测试验证通过
- [x] 可以重新启动训练

## 🎯 下一步

重新运行训练命令：
```bash
CUDA_VISIBLE_DEVICES=4 python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
    --work-dir work_dirs/bedlam_dual_3part_joints
```

应该不再出现 `unexpected keyword argument` 错误！
