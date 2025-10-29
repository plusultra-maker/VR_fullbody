# BEDLAM Dual View 实现详细说明文档

## 概述
本文档详细说明了基于 `TODO_list.md` 要求，对 BEDLAM Dual View 模型的实现和修改内容。

---

## 一、已完成的核心功能

### 1. ViT 预训练权重加载配置 ✅

**TODO 要求：**
- ViT backbone 初始化使用 ViT 发布模型的权重（与 egowholebody 一致）
- 路径：`pretrained_models/vitpose_base_coco_aic_mpii.pth`
- ego 的 fisheye vit backbone 和 3rd vit backbone 都使用此权重初始化
- **注意：两者的参数是完全独立的**

**实现位置：** `/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_train.py`

**具体修改：**
```python
model = dict(
    type='DualViewBodyPoseModel',
    pov_backbone=dict(
        type='ViT',
        img_size=(256, 192),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        pretrained='pretrained_models/vitpose_base_coco_aic_mpii.pth'  # ✅ POV ViT 预训练权重
    ),
    third_backbone=dict(
        type='ViT',
        img_size=(256, 192),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        pretrained='pretrained_models/vitpose_base_coco_aic_mpii.pth'  # ✅ 3rd ViT 预训练权重
    ),
    ...
)
```

**说明：**
- POV (ego view) backbone 和 Third (3rd view) backbone 均使用相同的预训练权重初始化
- 两个 backbone 的参数在训练过程中是**完全独立**更新的，互不影响
- 使用 ViTPose 在 COCO+AIC+MPII 数据集上预训练的权重，确保良好的初始化

---

### 2. SMPLX Forward Kinematics 集成 ✅

**TODO 要求：**
- 实现从 SMPLX 参数计算 Mo2Cap2 的 15 个 3D joint positions
- 使用 head 输出的 SMPLX 预测参数（body_pose, global_orient, betas）
- 3D joint 的计算方式与预处理时的方式一致，从而与 pkl 文件中的 3D joint 对齐
- 用于计算 3D joint MPJPE loss

**实现位置：** `/home/boyang_intern/VR_fullbody/mmpose/utils/smplx_utils.py`

**核心代码实现：**

#### 2.1 SMPLXForwardKinematics 类

```python
class SMPLXForwardKinematics:
    """SMPLX forward kinematics to compute 3D joints from SMPLX parameters."""
    
    def __init__(self, model_path='human_models/smplx'):
        """
        初始化 SMPLX 模型
        
        Args:
            model_path: SMPLX 模型文件路径
        
        关键参数：
            - model_type='smplx': 使用完整 SMPLX 模型
            - gender='male': 性别（与预处理保持一致）
            - use_hands=True: 启用手部模型
            - use_face=True: 启用面部模型
            - batch_size=1: ⚠️ 关键限制，SMPLX 模型的 batch_size 必须在创建时指定
            - use_pca=False: 不使用 PCA 降维
            - flat_hand_mean=False: 使用原始手部均值
        """
        self.smplx_model = smplx.create(
            model_path=model_path,
            model_type='smplx',
            gender='male',
            use_hands=True,
            use_face=True,
            batch_size=1,  # ⚠️ 固定为 1，后续通过循环处理批次
            use_pca=False,
            flat_hand_mean=False
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.smplx_model = self.smplx_model.to(self.device)
    
    def forward(self, body_pose, global_orient, betas):
        """
        从 SMPLX 参数计算 3D joints
        
        Args:
            body_pose: (B, 63) - 21个身体关节，每个3维旋转向量
            global_orient: (B, 3) - 全局旋转
            betas: (B, 10) - 身体形状参数
        
        Returns:
            joints: (B, 127, 3) - SMPLX 的 127 个 3D 关节位置
        
        实现策略：
            由于 SMPLX 模型的 batch_size 限制，采用循环处理每个样本：
            1. 遍历 batch 中的每个样本
            2. 为每个样本添加 dummy hand poses（左手45维 + 右手45维，全零）
            3. 调用 SMPLX forward，输入形状为 (1, dim)
            4. 提取 joints 输出 (1, 127, 3)
            5. 拼接所有样本的结果为 (B, 127, 3)
        """
        batch_size = body_pose.shape[0]
        device = body_pose.device
        
        all_joints = []
        for i in range(batch_size):
            # 准备单个样本的输入
            sample_body_pose = body_pose[i:i+1]  # (1, 63)
            sample_global_orient = global_orient[i:i+1]  # (1, 3)
            sample_betas = betas[i:i+1]  # (1, 10)
            
            # 添加 dummy hand poses（SMPLX 需要，但我们不使用）
            left_hand_pose = torch.zeros((1, 45), device=device)
            right_hand_pose = torch.zeros((1, 45), device=device)
            
            # SMPLX forward pass
            output = self.smplx_model(
                body_pose=sample_body_pose,
                global_orient=sample_global_orient,
                betas=sample_betas,
                left_hand_pose=left_hand_pose,
                right_hand_pose=right_hand_pose,
                return_verts=False
            )
            
            all_joints.append(output.joints)  # (1, 127, 3)
        
        # 拼接所有样本
        joints = torch.cat(all_joints, dim=0)  # (B, 127, 3)
        return joints
```

#### 2.2 Mo2Cap2 关节提取

```python
def extract_mo2cap2_joints(smplx_joints):
    """
    从 SMPLX 的 127 个关节中提取 Mo2Cap2 的 15 个关节
    
    Args:
        smplx_joints: (B, 127, 3) - SMPLX 完整关节
    
    Returns:
        mo2cap2_joints: (B, 15, 3) - Mo2Cap2 的 15 个身体关节
    
    Mo2Cap2 关节索引（与预处理脚本完全一致）：
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 18]
    
    对应关节名称：
        0: pelvis（骨盆）
        1: left_hip（左髋）
        2: right_hip（右髋）
        3: spine1（脊柱1）
        4: left_knee（左膝）
        5: right_knee（右膝）
        6: spine2（脊柱2）
        7: left_ankle（左踝）
        8: right_ankle（右踝）
        9: spine3（脊柱3）
        12: neck（颈部）
        15: head（头部）
        16: left_collar（左锁骨）
        17: right_collar（右锁骨）
        18: jaw（下颌）
    """
    mo2cap2_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 18]
    return smplx_joints[:, mo2cap2_indices, :]  # (B, 15, 3)
```

**关键技术细节：**

1. **SMPLX batch_size 限制问题：**
   - SMPLX 库在创建模型时需要指定 `batch_size` 参数
   - 该参数在模型创建后**无法动态修改**
   - 如果使用 `batch_size=2` 创建模型，后续 forward 时输入必须严格为 batch=2
   - **解决方案：** 使用 `batch_size=1` 创建模型，通过循环处理任意批次大小

2. **与预处理脚本对齐：**
   - 代码逻辑完全复制自 `/home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_my_bedlam_data.py`
   - 确保训练时的 3D joint 计算与预处理时生成的 GT 一致
   - Mo2Cap2 关节索引与预处理脚本完全相同

3. **测试验证：**
   - 创建了测试文件 `tests/test_smplx_simple.py`
   - 验证了 batch_size=2 的输入能正确输出：
     - SMPLX joints: `(2, 127, 3)` ✅
     - Mo2Cap2 joints: `(2, 15, 3)` ✅

---

### 3. 3D Joint MPJPE Loss 集成 ✅

**TODO 要求：**
- 只使用 3D joint loss，不使用任何 2D loss
- Loss 使用 SMPLX pose param loss 以及 3D joint loss
- 3D joint 的计算方式和预处理时用的方式一致

**实现位置：** `/home/boyang_intern/VR_fullbody/mmpose/models/heads/body_rotation_net.py`

**核心修改：**

```python
# 在 BodyRotationNet 类的 __init__ 中初始化 SMPLX FK
from mmpose.utils.smplx_utils import SMPLXForwardKinematics

class BodyRotationNet(nn.Module):
    def __init__(self, ...):
        super().__init__()
        ...
        # 初始化 SMPLX Forward Kinematics
        self.smplx_fk = SMPLXForwardKinematics(
            model_path='human_models/smplx'
        )

# 在 get_loss 方法中添加 3D joint loss 计算
def get_loss(self, output, target):
    """计算损失函数"""
    losses = dict()
    
    # 1. SMPLX 参数损失
    pred_body_pose = output['pred_body_pose']  # (B, 63)
    pred_global_orient = output['pred_global_orient']  # (B, 3)
    pred_betas = output['pred_betas']  # (B, 10)
    
    gt_body_pose = target['smplx_body_pose']  # (B, 63)
    gt_global_orient = target['smplx_global_orient']  # (B, 3)
    gt_betas = target['smplx_betas']  # (B, 10)
    
    # SMPLX 参数的 L1 loss
    losses['loss_body_pose'] = F.l1_loss(pred_body_pose, gt_body_pose)
    losses['loss_global_orient'] = F.l1_loss(pred_global_orient, gt_global_orient)
    losses['loss_betas'] = F.l1_loss(pred_betas, gt_betas)
    
    # 2. 3D Joint MPJPE Loss（核心新增）
    # 使用 SMPLX FK 计算预测的 3D joints
    with torch.no_grad():
        # 确保在正确的设备上
        pred_body_pose = pred_body_pose.to(self.smplx_fk.device)
        pred_global_orient = pred_global_orient.to(self.smplx_fk.device)
        pred_betas = pred_betas.to(self.smplx_fk.device)
    
    # Forward pass 得到 127 个 SMPLX joints
    pred_smplx_joints = self.smplx_fk.forward(
        body_pose=pred_body_pose,
        global_orient=pred_global_orient,
        betas=pred_betas
    )  # (B, 127, 3)
    
    # 提取 Mo2Cap2 的 15 个关节
    from mmpose.utils.smplx_utils import extract_mo2cap2_joints
    pred_joints_3d = extract_mo2cap2_joints(pred_smplx_joints)  # (B, 15, 3)
    
    # GT 3D joints（从数据集加载）
    gt_joints_3d = target['joints_3d']  # (B, 15, 3)
    
    # 计算 MPJPE（Mean Per Joint Position Error）
    # MPJPE = mean(||pred - gt||_2)
    joint_errors = torch.norm(pred_joints_3d - gt_joints_3d, dim=-1)  # (B, 15)
    losses['loss_joints_3d_mpjpe'] = joint_errors.mean()
    
    return losses
```

**Loss 权重配置（在 config 中）：**
```python
loss_cfg = dict(
    loss_body_pose_weight=1.0,      # Body pose 参数损失权重
    loss_global_orient_weight=1.0,   # Global orient 参数损失权重
    loss_betas_weight=0.1,           # Shape 参数损失权重（较小）
    loss_joints_3d_mpjpe_weight=10.0 # 3D joint MPJPE 损失权重（重要！）
)
```

**关键设计：**
1. **不使用 2D loss：** 严格遵循 TODO 要求，因为鱼眼相机的数学模型不确定，2D 投影可能不准确
2. **MPJPE 计算：** 使用欧氏距离的均值，标准的 3D 姿态估计评价指标
3. **与 GT 对齐：** 通过使用相同的 SMPLX FK 方法，确保预测的 3D joints 与数据集中的 GT 3D joints 在同一坐标系下

---

## 二、环境依赖修复

### 问题背景
在集成 SMPLX 过程中遇到了环境依赖问题：

**问题 1：mmcv 版本冲突**
```
AssertionError: MMCV==2.1.0 is used but incompatible. 
Please install mmcv>=1.3.8, <=1.8.0
```

**问题 2：numpy 版本不兼容**
```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.0.2
```

### 解决方案

**1. 安装正确的 mmcv 版本：**
```bash
# 使用 mim 安装 mmcv-full 1.7.1（自动处理 CUDA 兼容性）
mim install mmcv-full==1.7.1
```

**2. 降级 numpy：**
```bash
# SMPLX 需要 numpy < 2.0
pip install "numpy<2"
```

**最终环境配置：**
- `mmcv-full==1.7.1`
- `numpy==1.26.4`
- `torch==1.13.1+cu117`（根据 CUDA 版本）

---

## 三、代码结构说明

### 3.1 核心文件组织

```
VR_fullbody/
├── configs/egofullbody/
│   └── bedlam_dual_view_train.py          # ✅ 添加 ViT 预训练权重配置
├── mmpose/
│   ├── utils/
│   │   └── smplx_utils.py                 # ✅ 新增：SMPLX FK 模块
│   └── models/
│       └── heads/
│           └── body_rotation_net.py       # ✅ 修改：集成 3D joint loss
├── tests/
│   └── test_smplx_simple.py               # ✅ 新增：SMPLX FK 测试
└── human_models/
    └── smplx/                              # SMPLX 模型文件（需提前下载）
```

### 3.2 数据流程

```
训练数据流程：
1. 数据加载：pkl 文件 → GT (smplx_body_pose, smplx_global_orient, smplx_betas, joints_3d)
                         ↓
2. 模型前向：图像 → ViT Backbone → Fusion Transformer → Head → 预测 SMPLX 参数
                         ↓
3. SMPLX FK：预测参数 (body_pose, global_orient, betas) → SMPLX model → 127 joints
                         ↓
4. 关节提取：127 joints → Mo2Cap2 提取 → 15 joints
                         ↓
5. Loss 计算：pred_15_joints vs GT_15_joints → MPJPE loss
              pred_smplx_params vs GT_smplx_params → param loss
```

---

## 四、测试验证

### 4.1 SMPLX FK 模块测试

**测试文件：** `tests/test_smplx_simple.py`

**测试内容：**
```python
# 测试批次大小为 2 的输入
batch_size = 2
body_pose = torch.randn(batch_size, 63)      # 随机身体姿态
global_orient = torch.randn(batch_size, 3)   # 随机全局旋转
betas = torch.randn(batch_size, 10)          # 随机形状参数

# Forward pass
smplx_joints = smplx_fk.forward(body_pose, global_orient, betas)
print(f"✅ Forward pass successful")
print(f"   Output shape: {smplx_joints.shape}")  # 预期: torch.Size([2, 127, 3])

# 提取 Mo2Cap2 joints
mo2cap2_joints = extract_mo2cap2_joints(smplx_joints)
print(f"✅ Mo2Cap2 joints extracted")
print(f"   Shape: {mo2cap2_joints.shape}")  # 预期: torch.Size([2, 15, 3])
```

**测试结果：**
```
Testing SMPLX FK (Simple)
✅ SMPLX model loaded
✅ Forward pass successful
   Output shape: torch.Size([2, 127, 3])
✅ Mo2Cap2 joints extracted
   Shape: torch.Size([2, 15, 3])
✅ All tests passed!
```

### 4.2 预处理脚本验证

**参考文件：** `scripts/dataset_preprocess/preprocess_my_bedlam_data.py`

验证了预处理脚本中的 `smplx_forward()` 和 `extract_mo2cap2_joints()` 函数：
- ✅ 单样本测试：joints shape `(127, 3)` → Mo2Cap2 shape `(15, 3)`
- ✅ 与训练代码使用相同的逻辑和关节索引

---

## 五、待完成的工作（按优先级）

### 5.1 高优先级

**✅ 已完成：**
- [x] ViT 预训练权重加载配置
- [x] 3D joint MPJPE loss 实现
- [x] SMPLX Forward Kinematics 集成

### 5.2 中优先级

**⏸️ 部分完成：**
- [ ] **3D joint MPJPE evaluation metric**
  - 需要在评估阶段添加 MPJPE 计算
  - 用于与 baseline 对比性能
  - 需要修改评估脚本，添加 3D joint 误差统计

### 5.3 低优先级

**⏸️ 待实现：**
- [ ] **灵活的 task tokens 配置**
  - TODO 要求支持两个版本：
    1. **版本1：** 只有 body pose tokens (18个) + body pose head
    2. **版本2：** body tokens (18) + hand tokens (2) + shape token (1) + 对应的 3 个 heads
  - 需要在 config 中添加 `task_token_config` 参数
  - Head 的输出需要根据 task tokens 动态调整

---

## 六、完整的训练流程

### 6.1 启动训练

```bash
# 使用提供的训练脚本
bash scripts/run_bedlam_dual_training.sh

# 或直接使用 Python 命令
CUDA_VISIBLE_DEVICES=0,1 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_train.py \
    --work-dir work_dirs/bedlam_dual_view \
    --launcher pytorch
```

### 6.2 监控训练

**Loss 监控（重点关注）：**
- `loss_body_pose`: SMPLX body pose 参数损失
- `loss_global_orient`: SMPLX global orient 参数损失
- `loss_betas`: SMPLX shape 参数损失
- **`loss_joints_3d_mpjpe`**: 3D joint MPJPE 损失（核心指标！）

**期望行为：**
- 所有 loss 应该稳定下降
- `loss_joints_3d_mpjpe` 应该收敛到较小值（目标：< 100mm）

### 6.3 与 Baseline 对比

TODO 文档要求与 baseline 进行对比，主要关注：
1. **3D joint MPJPE** - 核心评价指标
2. 训练稳定性
3. 收敛速度

---

## 七、技术要点总结

### 7.1 关键设计决策

1. **不使用 2D loss**
   - 原因：鱼眼相机的数学模型不确定，2D 投影可能不准确
   - 解决：完全依赖 3D joint loss 和 SMPLX 参数 loss

2. **SMPLX batch_size=1 + 循环处理**
   - 原因：SMPLX 库的 batch_size 限制
   - 解决：创建时使用 batch_size=1，训练时循环处理每个样本

3. **Mo2Cap2 15 关节选择**
   - 原因：与数据集 GT 对齐
   - 关节索引：`[0,1,2,3,4,5,6,7,8,9,12,15,16,17,18]`

4. **独立的 ViT backbones**
   - POV backbone 和 Third backbone 参数完全独立
   - 都使用相同的预训练权重初始化

### 7.2 性能优化建议

1. **训练时 SMPLX FK 性能：**
   - 当前实现使用循环，对于大 batch 可能较慢
   - 可考虑：缓存 SMPLX 输出、使用更大的固定 batch_size

2. **Loss 权重调整：**
   - 3D joint loss 权重设为 10.0（较高）
   - Shape loss 权重设为 0.1（较低）
   - 可根据训练情况动态调整

---

## 八、参考文件清单

**配置文件：**
- `/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_train.py`

**核心代码：**
- `/home/boyang_intern/VR_fullbody/mmpose/utils/smplx_utils.py`
- `/home/boyang_intern/VR_fullbody/mmpose/models/heads/body_rotation_net.py`

**测试代码：**
- `/home/boyang_intern/VR_fullbody/tests/test_smplx_simple.py`

**参考实现：**
- `/home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_my_bedlam_data.py`

**文档：**
- `/home/boyang_intern/VR_fullbody/TODO_list.md` - 需求文档
- `/home/boyang_intern/VR_fullbody/DUAL_VIEW_IMPLEMENTATION_SUMMARY.md` - 之前的实现总结

---

## 九、问题排查指南

### 9.1 常见错误

**错误 1：mmcv 版本不兼容**
```bash
# 解决方案
mim install mmcv-full==1.7.1
```

**错误 2：numpy 版本过高**
```bash
# 解决方案
pip install "numpy<2"
```

**错误 3：SMPLX 模型文件缺失**
```bash
# 检查路径
ls -la human_models/smplx/
# 应包含：SMPLX_MALE.pkl, SMPLX_FEMALE.pkl 等
```

**错误 4：CUDA out of memory**
```bash
# 减小 batch size 或使用 gradient checkpointing
# 在 config 中设置：use_checkpoint=True
```

### 9.2 调试技巧

1. **验证 SMPLX FK 输出：**
```python
# 在 get_loss 中添加调试输出
print(f"Pred joints shape: {pred_joints_3d.shape}")
print(f"GT joints shape: {gt_joints_3d.shape}")
print(f"MPJPE: {losses['loss_joints_3d_mpjpe'].item():.4f}")
```

2. **检查 ViT 权重加载：**
```python
# 训练开始时会打印
# "load model from: pretrained_models/vitpose_base_coco_aic_mpii.pth"
```

---

## 十、总结

本次实现完成了 TODO_list.md 中的核心要求：

✅ **已完成（高优先级）：**
1. ViT 预训练权重加载配置
2. SMPLX Forward Kinematics 集成
3. 3D joint MPJPE loss 实现

⏸️ **待完成（中/低优先级）：**
1. 3D joint MPJPE evaluation metric
2. 灵活的 task tokens 配置

**下一步工作：**
1. 启动完整训练，验证 loss 收敛情况
2. 实现评估阶段的 MPJPE 计算
3. 与 baseline 进行性能对比
4. 根据结果调整 loss 权重和训练策略

---

**文档创建日期：** 2025年10月21日  
**作者：** GitHub Copilot  
**版本：** v1.0
