# Dual-View Code Modifications Summary

本文档总结了对dual-view系统代码的完整修改，确保pipeline从数据加载到loss计算的正确流程。

## 修改概览

根据TODO list的要求，我们对dual-view系统进行了以下核心修改：

### ✅ 1. Pipeline Transforms (ego_transform.py)

#### 1.1 添加 CropThirdViewByBbox 类
```python
class CropThirdViewByBbox:
    """
    使用预先计算的bbox裁剪third-view图像
    bbox格式: [x, y, w, h] (SMPLer-X style)
    """
```

**功能**: 
- 从img_metas中读取预先检测的bbox
- 裁剪third-view图像为person区域
- 验证bbox有效性（处理检测失败情况）
- 输出: 3:4纵向portrait图像 (aspect ratio = 0.75)

**数据流**: 
- Input: third_img (1280×720), bbox [x,y,w,h]
- Output: cropped third_img (variable size, 3:4 ratio)

#### 1.2 修改 ResizeImageDual 类
```python
class ResizeImageDual:
    """
    分别resize POV和3rd-view图像到不同目标尺寸
    """
```

**功能**:
- POV: 1024×1024 → 256×256 (square)
- 3rd: cropped bbox → 192×256 (portrait, 3:4 ratio)
- 保持两个视角不同的aspect ratio要求

**数据流**:
- POV: (B, 3, 1024, 1024) → (B, 3, 256, 256)
- 3rd: (B, 3, H, W) → (B, 3, 256, 192)

#### 1.3 移除 2D Projection Transforms
**删除以下类**:
- `Generate2DPoseDual`: 不再需要2D pose projection
- `Generate2DPoseConfidenceDual`: 不再需要2D confidence

**原因**: Dual-view模型采用end-to-end方式，不使用2D pose作为中间监督

---

### ✅ 2. Training Config (bedlam_dual_view_train.py)

#### 2.1 更新 data_cfg
```python
data_cfg = dict(
    img_res=256,           # POV resolution (square)
    img_res_third_h=256,   # 3rd-view height
    img_res_third_w=192,   # 3rd-view width
    # ...
)
```

#### 2.2 更新 Pipeline
```python
train_pipeline = [
    dict(type='LoadDualImageFromFile'),
    dict(type='CropThirdViewByBbox'),        # 新增: 使用bbox裁剪
    dict(type='ResizeImageDual',
         img_h=256, img_w=256,               # POV
         img_h_third=256, img_w_third=192),  # 3rd
    # ... 移除 Generate2DPoseDual ...
    dict(type='CollectDual',
         keys=['pov_img', 'third_img', ...],
         meta_keys=[..., 'wholebody_local_joints']),  # 新增meta key
]
```

#### 2.3 Task Tokens 确认
```python
task_tokens = dict(
    num_shape_tokens=1,      # 1个shape token
    num_body_pose_tokens=18, # 18个body pose tokens
    num_hand_tokens=0,       # 0个hand tokens (body-only版本)
)
# Total: 19 task tokens
```

**正确性**: ✅ 符合TODO要求（body-only baseline不需要hand tokens）

---

### ✅ 3. SMPLX Head (body_rotation_net.py)

#### 3.1 添加 joint_loss_type 参数
```python
class BodyRotationNet(nn.Module):
    def __init__(self, 
                 joint_loss_type='mo2cap2',  # 'mo2cap2' or 'wholebody'
                 ...):
```

**功能**: 
- 控制使用哪种joint loss
- `mo2cap2`: 15关节 body-only loss
- `wholebody`: 55关节 body+hands loss

#### 3.2 修改 get_loss() 方法
```python
def get_loss(self, output, target, target_weight=None,
             target_joints_3d_mo2cap2=None,    # GT mo2cap2 joints (B, 15, 3)
             target_joints_3d_wholebody=None): # GT wholebody joints (B, 55, 3)
```

**功能**:
- 同时接受两种GT joints
- 根据`joint_loss_type`自动选择使用哪种
- 如果对应GT不可用，跳过joint loss
- 生成对应的loss名称: `mpjpe_loss_mo2cap2` 或 `mpjpe_loss_wholebody`

**数据流**:
```
output (pred SMPLX params) → SMPLX FK → pred_joints_3d (127)
                                       ↓
                    extract_mo2cap2_joints / extract_wholebody_joints
                                       ↓
                          pred_joints_3d (15 or 55)
                                       ↓
                          compute_mpjpe(pred, GT)
```

---

### ✅ 4. SMPLX Utilities (smplx_utils.py)

#### 4.1 添加 extract_wholebody_joints 方法
```python
class SMPLXForwardKinematics:
    def extract_wholebody_joints(self, joints_3d):
        """
        从SMPLX 127个关节中提取Wholebody 55个关节
        
        包含：
        - 0-24: 身体25个关节
        - 25-39: 左手15个关节
        - 40-54: 右手15个关节
        """
        return joints_3d[:, :55, :]  # (B, 55, 3)
```

**对齐**: ✅ 与预处理脚本`preprocess_bedlam_dual_with_bbox.py`完全一致

#### 4.2 修改 smplx_to_joints 函数
```python
def smplx_to_joints(smplx_params, smplx_fk_module, 
                   extract_mo2cap2=False,
                   extract_wholebody=False):
    """
    支持提取mo2cap2或wholebody关节子集
    wholebody优先级高于mo2cap2
    """
```

**功能**:
- 支持三种输出: 127 joints (full), 15 joints (mo2cap2), 55 joints (wholebody)
- `extract_wholebody=True`: 输出55关节
- `extract_mo2cap2=True`: 输出15关节
- 两者都为False: 输出127关节

---

### ✅ 5. Model Forward (dual_view_pose.py)

#### 5.1 修改 forward_train() - 提取GT joints
```python
def forward_train(self, ...):
    # 7. Extract GT 3D joints from img_metas
    target_joints_3d_mo2cap2 = None
    target_joints_3d_wholebody = None
    
    if img_metas is not None:
        # 提取mo2cap2_local_joints (15关节，body-only)
        for meta in img_metas:
            if 'mo2cap2_local_joints' in meta:
                # ... stack to (B, 15, 3)
        
        # 提取wholebody_local_joints (55关节，body+hands)
        for meta in img_metas:
            if 'wholebody_local_joints' in meta:
                # ... stack to (B, 55, 3)
```

#### 5.2 传递GT joints到loss
```python
    # 8. Compute losses
    losses = self.smplx_head.get_loss(
        output, 
        target, 
        target_weight,
        target_joints_3d_mo2cap2=target_joints_3d_mo2cap2,      # 传递mo2cap2 GT
        target_joints_3d_wholebody=target_joints_3d_wholebody,  # 传递wholebody GT
    )
```

---

## 完整数据流图

```
┌─────────────────────────────────────────────────────────────────┐
│                    Dataset (bedlam_dual.py)                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
    Load from PKL: {
        'pov_img_path': str,
        'third_img_path': str,
        'bbox': [x, y, w, h],  ← 预先检测的bbox
        'mo2cap2_local_joints': (15, 3),  ← GT joints (body-only)
        'wholebody_local_joints': (55, 3), ← GT joints (body+hands)
        'smplx_params': {...}
    }
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                Pipeline Transforms (ego_transform.py)            │
├─────────────────────────────────────────────────────────────────┤
│ 1. LoadDualImageFromFile                                         │
│    POV: 1024×1024, 3rd: 1280×720                                │
│                                                                  │
│ 2. CropThirdViewByBbox  ← 新增                                  │
│    3rd: 1280×720 → bbox crop (3:4 ratio)                       │
│                                                                  │
│ 3. ResizeImageDual  ← 修改                                      │
│    POV: 1024×1024 → 256×256 (square)                           │
│    3rd: cropped → 192×256 (portrait)                           │
│                                                                  │
│ 4. NormalizeDual                                                 │
│    ImageNet mean/std normalization                               │
│                                                                  │
│ 5. CollectDual                                                   │
│    keys=['pov_img', 'third_img', ...]                          │
│    meta_keys=[..., 'wholebody_local_joints']  ← 新增           │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│              Model Forward (dual_view_pose.py)                   │
├─────────────────────────────────────────────────────────────────┤
│ 1. POV Backbone (UndistortViT)                                  │
│    (B, 3, 256, 256) → (B, N_patches, 768)                      │
│                                                                  │
│ 2. 3rd Backbone (ViT + Task Tokens)                            │
│    (B, 3, 256, 192) → image_tokens (B, M_patches, 768)        │
│                      → task_tokens (B, 19, 768)                │
│                                                                  │
│ 3. Cross-View Fusion (Transformer)                              │
│    (POV tokens, 3rd tokens, task tokens)                        │
│    → fused_task_tokens (B, 19, 768)                            │
│                                                                  │
│ 4. SMPLX Head (BodyRotationNet)                                 │
│    fused_task_tokens → SMPLX params:                            │
│    - root_pose: (B, 3)                                          │
│    - body_pose: (B, 63)                                         │
│    - shape: (B, 10)                                             │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│              Loss Computation (body_rotation_net.py)             │
├─────────────────────────────────────────────────────────────────┤
│ 1. SMPLX Parameter Loss                                          │
│    - root_pose: L1 loss                                         │
│    - body_pose: L1 loss                                         │
│    - shape: L1 loss                                             │
│                                                                  │
│ 2. 3D Joint Loss (conditional)                                   │
│    pred SMPLX params → SMPLX FK (smplx_utils.py)                │
│                      → joints_3d (B, 127, 3)                    │
│                      ↓                                           │
│    if joint_loss_type == 'mo2cap2':                             │
│        extract_mo2cap2_joints → (B, 15, 3)                      │
│        compute_mpjpe(pred, GT_mo2cap2)                          │
│    elif joint_loss_type == 'wholebody':                         │
│        extract_wholebody_joints → (B, 55, 3)                    │
│        compute_mpjpe(pred, GT_wholebody)                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 配置文件示例

### Mo2Cap2 Body-Only (15 joints)
```python
# configs/egofullbody/bedlam_dual_view_train.py
model = dict(
    smplx_head=dict(
        type='BodyRotationNet',
        joint_loss_type='mo2cap2',  # ← 使用15关节loss
        # ...
    )
)
```

### Wholebody (55 joints)
```python
# configs/egofullbody/bedlam_dual_view_wholebody.py
model = dict(
    smplx_head=dict(
        type='BodyRotationNet',
        joint_loss_type='wholebody',  # ← 使用55关节loss
        # ...
    )
)
```

---

## 关键设计决策

### 1. Bbox预处理 vs 在线检测
**决策**: 预处理阶段检测并保存bbox
**原因**:
- 训练时不需要运行MMDet，加速训练
- bbox结果可复用，确保实验可重复性
- 失败案例可提前过滤或标记

### 2. 不同视角的Image Resolution
**决策**: POV 256×256 (square), 3rd 192×256 (portrait)
**原因**:
- POV fisheye需要square保持对称性
- 3rd person是竖直人体，使用3:4 portrait更efficient
- 匹配SMPLer-X的bbox aspect ratio (0.75)

### 3. 2D Pose监督的移除
**决策**: 不使用2D projection作为中间监督
**原因**:
- End-to-end训练更简洁
- 3D loss已经提供足够监督
- 避免2D-3D不一致问题

### 4. 双Joint Loss支持
**决策**: 同时支持mo2cap2和wholebody两种模式
**原因**:
- 灵活切换body-only vs body+hands实验
- 代码复用，避免维护两个版本
- 便于消融实验对比

---

## 验证清单

### ✅ Pipeline验证
- [x] CropThirdViewByBbox正确读取并应用bbox
- [x] ResizeImageDual输出正确尺寸 (POV 256², 3rd 192×256)
- [x] 2D projection transforms已移除
- [x] meta_keys包含wholebody_local_joints

### ✅ Model验证
- [x] Task tokens数量正确 (19 = 1+18+0)
- [x] BodyRotationNet支持joint_loss_type切换
- [x] get_loss()接受两种GT joints参数
- [x] forward_train()正确提取并传递GT joints

### ✅ SMPLX FK验证
- [x] extract_wholebody_joints返回(B, 55, 3)
- [x] extract_mo2cap2_joints返回(B, 15, 3)
- [x] smplx_to_joints支持extract_wholebody标志
- [x] 关节索引与预处理脚本一致

### ✅ 代码质量
- [x] 所有修改文件无语法错误
- [x] 向后兼容性保持（默认参数）
- [x] 错误处理完善（bbox检测失败、GT缺失）
- [x] 注释清晰完整

---

## 待完成任务（后续工作）

### 1. CrossViewFusion Neck 验证
- [ ] 确认attention mechanism是full self-attention
- [ ] 估算参数量 (~500-1500万)
- [ ] 对比ViT backbone的速度

### 2. 完整训练测试
- [ ] 运行1个epoch验证pipeline正确性
- [ ] 检查loss curves是否合理
- [ ] 验证bbox失败案例的处理

### 3. 消融实验
- [ ] Mo2cap2 (15 joints) vs Wholebody (55 joints)
- [ ] 不同bbox scale factor (1.2x vs 1.25x)
- [ ] Task tokens数量的影响

### 4. 代码优化
- [ ] Bbox crop的GPU加速（当前CPU实现）
- [ ] Multi-resolution training support
- [ ] Distributed training测试

---

## 修改文件清单

1. **mmpose/datasets/pipelines/ego_transform.py**
   - 新增: `CropThirdViewByBbox` class
   - 修改: `ResizeImageDual` class (支持不同分辨率)
   - 移除: `Generate2DPoseDual`, `Generate2DPoseConfidenceDual`

2. **configs/egofullbody/bedlam_dual_view_train.py**
   - 修改: `data_cfg` (添加img_res_third_h/w)
   - 修改: `train_pipeline`, `val_pipeline` (更新transforms)
   - 修改: `meta_keys` (添加wholebody_local_joints)

3. **mmpose/models/heads/body_rotation_net.py**
   - 修改: `__init__()` (添加joint_loss_type参数)
   - 修改: `get_loss()` (支持mo2cap2和wholebody双模式)

4. **mmpose/utils/smplx_utils.py**
   - 新增: `SMPLXForwardKinematics.extract_wholebody_joints()`
   - 修改: `smplx_to_joints()` (添加extract_wholebody参数)

5. **mmpose/models/detectors/dual_view_pose.py**
   - 修改: `forward_train()` (提取并传递两种GT joints)

---

## 参考文档

- 预处理脚本: `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py`
- SMPLX关节定义: `mmpose/data/keypoints_mapping/smplx.py`
- 训练配置: `configs/egofullbody/bedlam_dual_view_train.py`
- TODO清单: `TODO_list.md`

---

**文档版本**: v1.0  
**最后更新**: 2024-01-XX  
**作者**: Boyang Intern Team  
**状态**: ✅ Core modifications completed, pending validation
