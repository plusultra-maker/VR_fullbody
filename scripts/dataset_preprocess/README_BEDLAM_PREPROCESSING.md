# BEDLAM数据预处理说明

## 📥 输入数据格式

### 图片数据
**路径**: `~/images/gendered_0_499/image_part1_0_499_pov/`

**文件命名规则**: `seq_{序列号}_frame_{帧号}_ego.png`

**示例**:
```
seq_000112_frame_0053_ego.png
seq_000112_frame_0054_ego.png
seq_000113_frame_0000_ego.png
```

### SMPLX标注数据
**路径**: `~/images/gendered_0_499/image_part1_0_499_gt_npz/`

**文件命名规则**: `seq_{序列号}.npz` (每个序列一个文件)

**NPZ内容结构**:
```python
{
    'betas': list or array (10,)              # 整个序列共享的身体shape参数
    'poses': list or array (N_frames, 165)    # 每帧的pose参数
    'global_ori': list or array (N_frames, 3) # 每帧的全局旋转
    'trans': list or array (N_frames, 3)      # 每帧的全局平移
    'gender': str 'male' or 'female'          # 性别
    'mocap_frame_rate': 30                    # 帧率
    'motion_info': ...                        # 其他元信息
}
```

**Pose参数拆分 (165维)**:
- `[0:63]`: body_pose (21个身体关节 × 3维旋转)
- `[63:108]`: left_hand_pose (15个左手关节 × 3维)
- `[108:153]`: right_hand_pose (15个右手关节 × 3维)
- `[153:156]`: jaw_pose (下巴)
- `[156:159]`: leye_pose (左眼)
- `[159:162]`: reye_pose (右眼)
- `[162:165]`: expression (表情参数的前3维)

---

## 🔄 预处理流程

### 脚本功能
`preprocess_my_bedlam_data.py` 执行以下操作：

1. **扫描图片**: 读取所有 `*_ego.png` 文件，解析序列号和帧号
2. **加载NPZ**: 读取对应序列的标注文件
3. **加载SMPLX模型**: 根据gender加载male/female/neutral模型
4. **SMPLX前向传播**: 
   - 将pose参数输入SMPLX模型
   - 获取127个3D关节位置 (包括身体、手部、脸部)
5. **关节提取**:
   - 提取15个Mo2Cap2身体关节 (用于身体姿态估计)
   - 提取55个Renderpeople关节 (身体+手部)
6. **保存PKL**: 将所有帧的数据保存为统一格式

---

## 📤 输出PKL格式

### 整体结构
```python
{
    'data_list': [
        {
            'img_path': 'seq_000112_frame_0053_ego.png',  # 图片文件名(相对路径)
            'depth_path': None,                            # 深度图路径(可选)
            'seg_path': None,                              # 分割图路径(可选)
            
            'mo2cap2_local_joints': np.array (15, 3),     # Mo2Cap2格式的15个身体关节
            'renderpeople_local_joints': np.array (55, 3), # Renderpeople格式的55个关节
            
            'smplx_params': {                              # 该帧的SMPLX参数
                'body_pose': np.array (63,),               # 身体姿态
                'betas': np.array (10,),                   # 身体形状
                'global_orient': np.array (3,),            # 全局旋转
                'transl': np.array (3,),                   # 全局平移
                'left_hand_pose': np.array (45,),          # 左手姿态
                'right_hand_pose': np.array (45,),         # 右手姿态
            }
        },
        # ... 更多帧
    ]
}
```

### 关节格式说明

#### Mo2Cap2关节 (15个)
用于身体姿态估计，不包含手部细节：
```
0: Pelvis        # 骨盆
1: L_Hip         # 左髋
2: R_Hip         # 右髋
3: Spine1        # 脊柱1
4: L_Knee        # 左膝
5: R_Knee        # 右膝
6: Spine2        # 脊柱2
7: L_Ankle       # 左脚踝
8: R_Ankle       # 右脚踝
9: Spine3        # 脊柱3
10: Neck         # 颈部
11: Head         # 头部
12: L_Shoulder   # 左肩
13: R_Shoulder   # 右肩
14: L_Elbow      # 左肘
```

#### Renderpeople关节 (55个)
包含身体和手部细节（简化版，不含脸部）：
- 前22个: 主要身体关节
- 接下来: 左手关节
- 最后: 右手关节

---

## 🚀 使用方法

### 1. 安装依赖
```bash
pip install smplx torch numpy tqdm
```

### 2. 准备SMPLX模型
从 https://smpl-x.is.tue.mpg.de/ 下载并放置：
```
human_models/smplx/
├── SMPLX_MALE.npz
├── SMPLX_FEMALE.npz
└── SMPLX_NEUTRAL.npz
```

### 3. 运行预处理

**基本用法**:
```bash
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --smplx_dir ~/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/train.pkl
```

**使用CPU** (如果没有GPU):
```bash
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --smplx_dir ~/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/train.pkl \
    --cpu
```

**调试模式**:
```bash
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir ~/images/gendered_0_499/image_part1_0_499_pov \
    --smplx_dir ~/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/my_bedlam_ego/annotations/train.pkl \
    --debug
```

### 4. 验证输出

```python
import pickle
import numpy as np

# 加载PKL
with open('data/my_bedlam_ego/annotations/train.pkl', 'rb') as f:
    data = pickle.load(f)

# 查看统计信息
print(f"总帧数: {len(data['data_list'])}")

# 查看第一帧
sample = data['data_list'][0]
print(f"图片路径: {sample['img_path']}")
print(f"Mo2Cap2关节形状: {sample['mo2cap2_local_joints'].shape}")
print(f"Renderpeople关节形状: {sample['renderpeople_local_joints'].shape}")
print(f"SMPLX参数: {list(sample['smplx_params'].keys())}")
```

---

## 📊 处理后的数据统计

### 预期输出
- **帧数**: 取决于你有多少张图片（应该等于图片数量）
- **文件大小**: 约 500-1000 bytes/frame (取决于关节精度)
- **处理速度**: 
  - GPU: ~50-100 frames/sec
  - CPU: ~5-10 frames/sec

### 示例输出
```
================================================================================
🚀 BEDLAM数据预处理脚本
================================================================================

📦 Loading SMPLX models from: human_models/smplx
   Using device: cuda
   Loading male model...
   Loading female model...
   Loading neutral model...
   ✅ SMPLX models loaded

🔍 扫描图片文件...
   找到 50000 张图片
   找到 500 个序列

📦 加载序列标注...
Loading NPZ files: 100%|████████████| 500/500 [00:05<00:00, 98.5it/s]
   成功加载 500 个序列的标注

🔄 处理每一帧...
Processing frames: 100%|████████████| 500/500 [10:23<00:00, 0.80it/s]

✅ Processed 50000 frames in total

💾 Saving to: data/my_bedlam_ego/annotations/train.pkl
✅ Done!

📊 Dataset statistics:
   Total frames: 50000
   Output file: data/my_bedlam_ego/annotations/train.pkl
   File size: 456.78 MB

📋 Sample data item:
   img_path: seq_000112_frame_0053_ego.png
   mo2cap2_joints shape: (15, 3)
   renderpeople_joints shape: (55, 3)
   smplx_params keys: ['body_pose', 'betas', 'global_orient', 'transl', 'left_hand_pose', 'right_hand_pose']
```

---

## ⚠️ 注意事项

### 1. 数据对齐问题
- 确保图片和NPZ文件的序列号一致
- 确保帧号在NPZ的有效范围内
- 脚本会自动跳过不匹配的数据

### 2. Gender支持
- 脚本会根据NPZ中的gender字段自动选择male/female模型
- 如果gender不支持，会回退到neutral模型
- 建议同时准备male、female、neutral三个模型

### 3. 内存使用
- 处理大量数据时，内存使用约为: `N_frames × 5KB`
- 50000帧约需要 ~250MB 内存
- 如果内存不足，可以分批处理后合并PKL

### 4. 坐标系
- 输出的关节坐标是**相机坐标系**（egocentric）
- 如果需要世界坐标系，需要在training config中添加坐标变换

---

## 🔧 常见问题排查

### 问题1: NPZ加载失败
```
❌ 加载NPZ失败 seq_000112.npz: ...
```
**原因**: NPZ文件可能损坏或格式不对
**解决**: 检查NPZ文件是否完整，尝试手动加载：
```python
import numpy as np
data = np.load('seq_000112.npz', allow_pickle=True)
print(data.files)  # 查看包含的字段
```

### 问题2: SMPLX前向失败
```
❌ SMPLX前向失败 seq_000112_frame_0053_ego.png: ...
```
**原因**: SMPLX参数维度不匹配
**解决**: 检查pose参数维度，确保：
- body_pose: (63,)
- left_hand_pose: (45,)
- right_hand_pose: (45,)

### 问题3: 图片序列号解析失败
```
⚠️  跳过文件: some_image.png (Cannot parse filename: ...)
```
**原因**: 文件命名不符合 `seq_{xxx}_frame_{yyy}_ego.png` 格式
**解决**: 重命名文件或修改 `parse_filename` 函数

---

## 📝 下一步

预处理完成后，继续：
1. 创建软链接: `ln -s ~/images/gendered_0_499/image_part1_0_499_pov data/my_bedlam_ego/images`
2. 修改training config中的路径
3. 开始训练: `python tools/train.py configs/egofullbody/my_bedlam_ego_train.py`

详见 [MY_BEDLAM_TRAINING_GUIDE.md](../../MY_BEDLAM_TRAINING_GUIDE.md)
