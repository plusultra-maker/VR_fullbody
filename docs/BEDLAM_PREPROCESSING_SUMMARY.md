# 🎯 BEDLAM数据预处理完整方案

## 📋 核心要点总结

### 你的数据特点
- **图片**: 所有帧在一个文件夹下，命名为 `seq_{序列号}_frame_{帧号}_ego.png`
- **标注**: 每个序列一个npz文件，包含整个序列的motion数据 (betas, poses, global_ori, trans)
- **Pose格式**: 165维 = body(63) + left_hand(45) + right_hand(45) + 其他(12)

### 预处理做了什么

```
原始数据                预处理脚本                  输出PKL
┌─────────────┐        ┌──────────────┐         ┌─────────────────┐
│ 图片文件夹   │        │ 1. 解析文件名 │         │ data_list: [    │
│ seq_xxx_... │───────>│ 2. 匹配序列   │────────>│   {             │
│             │        │ 3. SMPLX前向  │         │     img_path,   │
│ NPZ标注     │        │ 4. 提取关节   │         │     joints_3d,  │
│ seq_xxx.npz │───────>│ 5. 保存PKL   │         │     smplx_params│
└─────────────┘        └──────────────┘         │   }, ...        │
                                                 └─────────────────┘
```

**关键转换**:
1. **165维pose** → 拆分为 body(63) + left_hand(45) + right_hand(45)
2. **SMPLX参数** → 前向传播 → **127个3D关节**
3. **127关节** → 提取 → **15个Mo2Cap2关节** (身体) + **55个Renderpeople关节** (身体+手)

---

## 🚀 快速开始

### 1. 运行预处理脚本

```bash
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --smplx_dir ~/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/train.pkl
```

**输出内容**:
```python
{
    'data_list': [
        {
            # 图片路径（文件名）
            'img_path': 'seq_000112_frame_0053_ego.png',
            
            # 3D关节位置（相机坐标系）
            'mo2cap2_local_joints': np.array(15, 3),        # 15个身体关节
            'renderpeople_local_joints': np.array(55, 3),   # 55个关节(身体+手)
            
            # 原始SMPLX参数（用于后续处理或可视化）
            'smplx_params': {
                'body_pose': np.array(63,),        # 身体姿态
                'betas': np.array(10,),            # 身体形状
                'global_orient': np.array(3,),     # 全局旋转
                'transl': np.array(3,),            # 全局平移
                'left_hand_pose': np.array(45,),   # 左手姿态
                'right_hand_pose': np.array(45,),  # 右手姿态
            },
            
            # 可选字段
            'depth_path': None,
            'seg_path': None,
        },
        # ... 更多帧 (每张图片对应一个dict)
    ]
}
```

### 2. 验证输出

```bash
python scripts/dataset_preprocess/test_pkl_data.py \
    --pkl_file data/my_bedlam_ego/annotations/train.pkl \
    --img_root ~/images/gendered_0_499/image_part1_0_499_pov
```

### 3. 准备训练数据目录

```bash
# 创建软链接（避免复制大量图片）
ln -s ~/images/gendered_0_499/image_part1_0_499_pov data/my_bedlam_ego/images

# 最终目录结构
data/my_bedlam_ego/
├── images/              # 软链接到原始图片
│   └── seq_*_frame_*_ego.png
└── annotations/
    └── train.pkl        # 预处理后的标注
```

---

## 📊 数据格式详解

### NPZ → PKL 的完整转换

#### 输入: NPZ文件 (每个序列一个)
```python
{
    'betas': [10个float],              # 整个序列共享
    'poses': [[165个float], ...],      # 每帧165维pose
    'global_ori': [[3个float], ...],   # 每帧全局旋转
    'trans': [[3个float], ...],        # 每帧全局平移
    'gender': 'male' or 'female',
    'mocap_frame_rate': 30
}
```

#### 输出: PKL文件 (每一帧一个dict)
```python
{
    'img_path': str,                           # 图片文件名
    'mo2cap2_local_joints': (15, 3),          # 从SMPLX计算得到
    'renderpeople_local_joints': (55, 3),     # 从SMPLX计算得到
    'smplx_params': {
        'body_pose': (63,),                    # poses[0:63]
        'left_hand_pose': (45,),               # poses[63:108]
        'right_hand_pose': (45,),              # poses[108:153]
        'betas': (10,),                        # 整个序列共享
        'global_orient': (3,),                 # global_ori
        'transl': (3,)                         # trans
    }
}
```

### 为什么需要SMPLX前向传播？

原始NPZ只有**参数化表示**（poses, betas等），没有显式的**3D关节位置**。

训练模型需要3D关节作为监督信号，所以必须：
```
SMPLX参数 → SMPLX模型 → 127个3D关节 → 提取15个/55个关节
```

---

## 🔧 脚本核心逻辑

### 1. 文件名解析 (`parse_filename`)
```python
'seq_000112_frame_0053_ego.png' 
    → seq_id='000112', frame_id='0053'
```

### 2. 序列匹配
```python
图片: seq_000112_frame_0053_ego.png
NPZ:  seq_000112.npz
      ↓
      poses[53] → 该帧的165维pose
```

### 3. Pose拆分 (`split_pose_params`)
```python
poses[53] = [165维]
  ├─ [0:63]    → body_pose
  ├─ [63:108]  → left_hand_pose
  ├─ [108:153] → right_hand_pose
  └─ [153:165] → jaw, eye, expression (暂时忽略)
```

### 4. SMPLX前向 (`smplx_forward`)
```python
输入: {body_pose, betas, global_orient, transl, left_hand_pose, right_hand_pose}
      ↓
   SMPLX模型前向传播
      ↓
输出: joints (127, 3)  # 所有关节的3D位置
```

### 5. 关节提取
```python
127个SMPLX关节
  ├─ extract_mo2cap2_joints()      → 15个身体关节
  └─ extract_renderpeople_joints() → 55个关节(身体+手)
```

---

## 🎓 与EgoWholeBody论文的对应关系

| 论文中的数据格式 | 你的数据 | 预处理后 |
|----------------|---------|---------|
| EgoWholeBody合成数据 | BEDLAM真实数据 | 统一PKL格式 |
| Blender渲染 | 实际拍摄 | 图片路径 |
| SMPL-X参数 | NPZ中的poses等 | smplx_params字典 |
| 15个Mo2Cap2关节 | 从SMPLX计算 | mo2cap2_local_joints |
| 热图监督 | 3D关节位置 | renderpeople_local_joints |

**训练时数据流**:
```
PKL → Dataset类 → Pipeline变换 → 模型
         ↓
  加载img_path对应的图片
  使用mo2cap2_local_joints作为GT
```

---

## ⚠️ 重要注意事项

### 1. 关节索引映射需确认
脚本中的 `extract_mo2cap2_joints` 使用的索引是**示例**，需要参考项目中的 `joint_converter.py` 确认正确映射：

```python
# mmpose/datasets/datasets/egocentric/joint_converter.py
# 查找SMPLX → Mo2Cap2的映射关系
```

### 2. Gender支持
脚本会根据NPZ中的gender字段自动选择模型：
- `'male'` → SMPLX_MALE.npz
- `'female'` → SMPLX_FEMALE.npz
- 其他 → SMPLX_NEUTRAL.npz

### 3. 坐标系说明
输出的3D关节坐标是**相机坐标系**（egocentric view），原点在相机位置。

如果需要世界坐标系，需要在后续training pipeline中添加坐标变换。

---

## 📈 后续步骤

1. ✅ **预处理数据** (当前步骤)
2. ⏭️ 修改 `configs/egofullbody/my_bedlam_ego_train.py` 中的路径
3. ⏭️ 注册数据集到 `mmpose/datasets/datasets/egocentric/__init__.py` (已完成)
4. ⏭️ 运行训练: `python tools/train.py configs/egofullbody/my_bedlam_ego_train.py`

---

## 📚 相关文档

- **详细说明**: `README_BEDLAM_PREPROCESSING.md`
- **训练指南**: `MY_BEDLAM_TRAINING_GUIDE.md`
- **数据集类**: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`
- **Training config**: `configs/egofullbody/my_bedlam_ego_train.py`

---

## 💡 常见问题

**Q: 为什么不直接使用NPZ中的poses？**  
A: NPZ中是参数化表示，模型训练需要显式的3D关节位置作为监督。

**Q: 处理速度慢怎么办？**  
A: 使用GPU (`--cpu` 不加)，或者先处理一部分数据测试。

**Q: 关节映射不对怎么办？**  
A: 参考 `joint_converter.py` 中的 `dset_to_body_model` 函数，确认SMPLX→Mo2Cap2的正确索引。

**Q: 可以只处理body不处理手吗？**  
A: 可以，在Dataset类中设置 `joint_type='mo2cap2'` 只使用15个身体关节。
