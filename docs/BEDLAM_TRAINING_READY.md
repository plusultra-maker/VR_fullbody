# BEDLAM数据集训练准备清单

## ✅ 已完成

1. **数据预处理** ✅
   - 处理了31291帧图片
   - 生成了PKL标注文件: `data/my_bedlam_ego/annotations/train.pkl`
   - 文件大小: 56.50 MB
   - 包含内容:
     - Mo2Cap2关节 (15, 3)
     - Renderpeople关节 (55, 3)
     - SMPLX参数 (body_pose, betas, global_orient, transl, hand poses)

2. **数据目录结构** ✅
   ```
   data/my_bedlam_ego/
   ├── annotations/
   │   └── train.pkl (31291 frames)
   └── images/ -> ~/images/gendered_0_499/image_part1_0_499_pov/
   ```

3. **Dataset实现** ✅
   - 文件: `mmpose/datasets/datasets/egocentric/my_bedlam_ego_dataset.py`
   - 类名: `MyBedlamEgoDataset`
   - 已注册到DATASETS

4. **训练配置文件** ✅
   - 文件: `configs/egofullbody/my_bedlam_ego_train.py`
   - 模型: UndistortViT + Heatmap3DNet
   - Pipeline已配置

5. **相机标定文件** ✅
   - 位置: `mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json`

6. **SMPLX模型** ✅
   - Male: `human_models/smplx/SMPLX_MALE.npz`
   - Female: `human_models/smplx/SMPLX_FEMALE.npz`

---

## ⚠️ 待完成事项

### 1. 创建验证集和测试集

目前只有训练集，需要创建验证集和测试集的PKL文件。

**选项A: 从训练集分割**
```bash
cd /home/boyang_intern/VR_fullbody
python <<EOF
import pickle
import numpy as np

# 加载训练集
with open('data/my_bedlam_ego/annotations/train.pkl', 'rb') as f:
    data = pickle.load(f)

# 分割数据集
all_data = data['data_list']
np.random.seed(42)
indices = np.random.permutation(len(all_data))

# 80% train, 10% val, 10% test
n_train = int(len(all_data) * 0.8)
n_val = int(len(all_data) * 0.1)

train_data = [all_data[i] for i in indices[:n_train]]
val_data = [all_data[i] for i in indices[n_train:n_train+n_val]]
test_data = [all_data[i] for i in indices[n_train+n_val:]]

# 保存
with open('data/my_bedlam_ego/annotations/train_split.pkl', 'wb') as f:
    pickle.dump({'data_list': train_data}, f)
with open('data/my_bedlam_ego/annotations/val.pkl', 'wb') as f:
    pickle.dump({'data_list': val_data}, f)
with open('data/my_bedlam_ego/annotations/test.pkl', 'wb') as f:
    pickle.dump({'data_list': test_data}, f)

print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
EOF
```

**选项B: 先用训练集进行训练，后续再添加验证集**
- 修改配置文件，让val和test都使用train.pkl（test_mode=True）
- 这样可以先验证训练流程是否正常

### 2. 更新配置文件中的路径

编辑 `configs/egofullbody/my_bedlam_ego_train.py`:

```python
# 修改相机参数路径（使用项目中已有的）
fisheye_camera_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'

# 在data_cfg中更新
data_cfg = dict(
    # ...
    camera_param_path=fisheye_camera_path,  # 确保使用正确的路径
)
```

### 3. 检查Dataset类中的问题

`my_bedlam_ego_dataset.py` 文件末尾有重复的代码需要删除：

```python
# 删除这两行（在文件末尾）:
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        results = self.prepare_data(idx)
        return self.pipeline(results)
```

### 4. 注册Dataset到__init__.py

确保在 `mmpose/datasets/datasets/egocentric/__init__.py` 中注册:

```python
from .my_bedlam_ego_dataset import MyBedlamEgoDataset

__all__ = [..., 'MyBedlamEgoDataset']
```

### 5. 下载预训练模型（可选）

如果要使用预训练模型加速训练:
- ViT Base预训练权重
- 或者从其他数据集训练好的checkpoint

---

## 🚀 开始训练

### 快速测试训练（推荐先做）

1. **创建简单的验证集**（暂时复用训练集）:
```bash
cd /home/boyang_intern/VR_fullbody
cp data/my_bedlam_ego/annotations/train.pkl data/my_bedlam_ego/annotations/val.pkl
cp data/my_bedlam_ego/annotations/train.pkl data/my_bedlam_ego/annotations/test.pkl
```

2. **修复Dataset类**:
```bash
# 删除my_bedlam_ego_dataset.py末尾的重复代码
```

3. **测试数据加载**:
```bash
python -c "
from mmpose.datasets import build_dataset
import configs.egofullbody.my_bedlam_ego_train as cfg_module

dataset = build_dataset(cfg_module.data['train'])
print(f'Dataset size: {len(dataset)}')
sample = dataset[0]
print(f'Sample keys: {list(sample.keys())}')
"
```

4. **开始训练**:
```bash
# 单GPU训练
python tools/train.py configs/egofullbody/my_bedlam_ego_train.py

# 多GPU训练 (如果有多个GPU)
bash tools/dist_train.sh configs/egofullbody/my_bedlam_ego_train.py 2
```

---

## 📝 训练配置建议

### 初次训练建议

1. **降低batch size**（如果显存不足）:
   ```python
   data = dict(
       samples_per_gpu=16,  # 从32降到16
       workers_per_gpu=2,   # 从4降到2
   )
   ```

2. **减少训练epoch**（快速验证）:
   ```python
   total_epochs = 5  # 先训练5个epoch看看效果
   ```

3. **启用检查点保存**:
   ```python
   checkpoint_config = dict(interval=1)  # 每个epoch保存一次
   ```

4. **添加日志配置**:
   ```python
   log_config = dict(
       interval=50,
       hooks=[
           dict(type='TextLoggerHook'),
           # dict(type='TensorboardLoggerHook'),  # 可选
       ]
   )
   ```

---

## 🔍 常见问题排查

### 问题1: 相机参数文件路径错误
```
FileNotFoundError: data/fisheye_camera_params.json
```
**解决**: 使用项目中已有的文件
```python
camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
```

### 问题2: Dataset找不到
```
KeyError: 'MyBedlamEgoDataset' is not in the dataset registry
```
**解决**: 检查__init__.py是否正确导入

### 问题3: 显存不足
```
CUDA out of memory
```
**解决**: 
- 降低 `samples_per_gpu`
- 降低图像分辨率
- 使用梯度累积

### 问题4: 数据加载慢
**解决**:
- 增加 `workers_per_gpu`
- 使用SSD存储数据
- 预加载数据到内存

---

## 📊 预期训练时间

基于31291帧训练数据：
- 单GPU (RTX 3090): ~2-3小时/epoch
- 2 GPU: ~1-1.5小时/epoch
- 4 GPU: ~30-45分钟/epoch

**建议**: 先用小batch size训练1-2个epoch，确保流程正常后再进行完整训练。

---

## ✅ 下一步

完成上述待办事项后，你就可以：
1. 运行训练脚本
2. 监控训练日志
3. 评估模型性能
4. 调整超参数优化结果

祝训练顺利！🎉
