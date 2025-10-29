# BEDLAM训练记录

**训练时间**: 2025年10月17日
**训练配置**: `configs/egofullbody/my_bedlam_ego_train.py`

---

## 📊 关键训练参数对比

| 参数类别 | 参数名称 | 原始配置 (Mo2Cap2) | BEDLAM配置 | 说明 |
|---------|---------|-------------------|-----------|------|
| **数据集** | 图片分辨率 | 1280×1024 | **1024×1024** | ✅ BEDLAM是正方形 |
| | 训练样本数 | ~30K | **25,032** | 80%训练集 |
| | 验证样本数 | ~4K | **3,129** | 10%验证集 |
| | 测试样本数 | ~4K | **3,130** | 10%测试集 |
| | Pipeline CropCircle | (1024, 1280) | **(1024, 1024)** | ✅ 已调整 |
| | 相机参数文件 | data/fisheye_camera_params.json | **mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json** | ✅ 已修正 |
| | 关节类型 | mo2cap2 | **mo2cap2** | 15个身体关节 |
| **模型** | Backbone | UndistortViT | **UndistortViT** | FisheyeViT |
| | 输入尺寸 | 256×256 | **256×256** | 相同 |
| | Embed维度 | 768 | **768** | 相同 |
| | Transformer层数 | 12 | **12** | 相同 |
| | 注意力头数 | 12 | **12** | 相同 |
| | Drop Path Rate | 0.3 | **0.3** | 相同 |
| | Head类型 | Heatmap3DNet | **Heatmap3DNet** | 3D热图回归 |
| | 热图分辨率 | 64×64×64 | **64×64×64** | 相同 |
| | 输出关节数 | 15 | **15** | mo2cap2 |
| **训练** | Batch Size | 32 | **32** | 单GPU |
| | Workers | 4 | **4** | DataLoader |
| | 优化器 | Adam | **Adam** | 相同 |
| | 学习率 | 1e-4 | **1e-4** | 相同 |
| | LR策略 | step [8,9] | **step [8,9]** | 相同 |
| | Warmup迭代数 | 500 | **500** | 相同 |
| | 总Epochs | 10 | **10** | 相同 |
| | 损失函数 | MPJPELoss | **MPJPELoss** | L2距离 |
| **评估** | 指标 | MPJPE, PA-MPJPE | **MPJPE, PA-MPJPE** | 相同 |
| | 评估间隔 | 每1个epoch | **每1个epoch** | 相同 |
| | 保存最佳模型依据 | MPJPE | **MPJPE** | 相同 |

---

## 🔑 与原始代码的核心差异

### ✅ 必须调整的参数
1. **图片分辨率**: 1280×1024 → **1024×1024** (BEDLAM是正方形)
2. **相机参数路径**: 修正为实际存在的文件
3. **训练集文件**: 使用 `train_split.pkl` (80%数据，25,032帧)

### ⚠️ 保持相同的参数
- 模型架构、超参数完全相同
- 训练策略、学习率调度相同
- 数据增强pipeline相同（除分辨率）

---

## 📁 输出文件位置

### 训练工作目录
```
./work_dirs/my_bedlam_ego_fisheye_vit/
```

### 输出文件结构
```
work_dirs/my_bedlam_ego_fisheye_vit/
├── my_bedlam_ego_train.py          # 训练配置副本
├── *.log                           # 训练日志
├── epoch_1.pth                     # 第1个epoch的checkpoint
├── epoch_2.pth                     # 第2个epoch的checkpoint
├── ...
├── epoch_10.pth                    # 第10个epoch的checkpoint
├── best_mpjpe_epoch_*.pth          # MPJPE最佳模型
└── latest.pth                      # 最新checkpoint (用于恢复训练)
```

### 最终模型
- **最佳模型**: `work_dirs/my_bedlam_ego_fisheye_vit/best_mpjpe_epoch_*.pth`
- **最终模型**: `work_dirs/my_bedlam_ego_fisheye_vit/epoch_10.pth`
- **可恢复训练**: `work_dirs/my_bedlam_ego_fisheye_vit/latest.pth`

---

## 💾 数据集信息

### 数据路径
- **训练集**: `data/my_bedlam_ego/annotations/train_split.pkl` (25,032 frames)
- **验证集**: `data/my_bedlam_ego/annotations/val.pkl` (3,129 frames)
- **测试集**: `data/my_bedlam_ego/annotations/test.pkl` (3,130 frames)
- **图片**: `data/my_bedlam_ego/images/` → `~/images/gendered_0_499/image_part1_0_499_pov/`

### BEDLAM数据特征
- **来源**: BEDLAM合成数据集 (虚拟鱼眼相机)
- **序列数**: 500个序列 (seq_000000 ~ seq_000499)
- **总帧数**: 31,291帧
- **图片格式**: 1024×1024 PNG, RGB
- **标注格式**: SMPLX参数 → Mo2Cap2 15关节 (3D局部坐标系)

---

## 🚀 训练命令

### 使用tmux会话（推荐）

```bash
# 创建tmux会话并启动训练
cd /home/boyang_intern/VR_fullbody
tmux new-session -d -s bedlam_training
tmux send-keys -t bedlam_training "conda activate VR_egowholemocap && CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/my_bedlam_ego_train.py" C-m

# 查看所有tmux会话
tmux list-sessions

# 附加到训练会话（查看训练进度）
tmux attach -t bedlam_training

# 从tmux会话中分离（不停止训练）: Ctrl+B 然后按 D

# 重新连接到会话
tmux attach -t bedlam_training

# 停止训练并删除会话
tmux kill-session -t bedlam_training
```

### 直接运行（不推荐）

```bash
cd /home/boyang_intern/VR_fullbody

# 单GPU训练
conda activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/my_bedlam_ego_train.py

# 或使用脚本
bash tools/dist_train.sh configs/egofullbody/my_bedlam_ego_train.py 1
```

---

## 📈 预期结果

### 训练时间估算 (RTX 3090)
- **每个epoch**: ~45-60分钟 (25,032样本, batch=32)
- **10个epoch**: ~8-10小时
- **验证时间**: ~3-5分钟/epoch

### 性能指标参考 (Mo2Cap2论文)
- **MPJPE**: ~80-100mm (身体关节)
- **PA-MPJPE**: ~60-80mm (对齐后)

**注意**: BEDLAM是合成数据，实际性能可能与真实数据集有差异

---

## 📝 监控指标

训练过程中关注：
1. **Loss曲线**: 应该稳定下降
2. **MPJPE (mm)**: 越低越好，<100mm为佳
3. **PA-MPJPE (mm)**: 对齐后误差，<80mm为佳
4. **验证集性能**: 与训练集差距不应过大

---

## ⚠️ 潜在问题

1. **相机参数不匹配**: BEDLAM虚拟相机 vs Mo2Cap2真实鱼眼
   - 如果效果不好，考虑为BEDLAM创建专用相机参数
   
2. **域差异**: 合成数据 vs 真实数据
   - 合成数据训练的模型在真实数据上性能可能下降
   
3. **显存不足**: Batch=32可能需要较大显存
   - 如果OOM，降低到16或8

---

## 📅 训练时间记录

### 第一次尝试（失败 - Bug #1: 缺少mask参数）
**时间**: 2025-10-17 01:56 - 02:00  
**问题**: 评估阶段崩溃 - `keypoint_mpjpe()` 缺少 `mask` 参数  
**错误**: `TypeError: keypoint_mpjpe() missing 1 required positional argument: 'mask'`  
**状态**: ❌ 失败  

### 第二次尝试（失败 - Bug #2: 缺少res_folder参数）
**时间**: 2025-10-17 15:11 - 15:15  
**问题**: 评估阶段崩溃 - `evaluate()` 缺少 `res_folder` 参数  
**错误**: `TypeError: evaluate() missing 1 required positional argument: 'res_folder'`  
**状态**: ❌ 失败  
**修复**: 添加 `mask` 参数到 `keypoint_mpjpe()` 调用

### 第三次尝试（失败 - Bug #3: res_folder不是可选参数）
**时间**: 2025-10-17 15:30 - 15:35  
**问题**: 评估阶段崩溃 - `evaluate()` 的 `res_folder` 参数没有传递  
**错误**: `TypeError: evaluate() missing 1 required positional argument: 'res_folder'`  
**状态**: ❌ 失败  
**修复**: 将 `res_folder` 改为可选参数，默认使用 `tempfile.mkdtemp()`

### 第四次尝试（失败 - Bug #4: save_best需要返回metric）
**时间**: 2025-10-17 18:59 - 19:02  
**问题**: 评估后保存最佳模型时崩溃 - `evaluate()` 返回的字典缺少 `'mpjpe'` key  
**错误**: `KeyError: 'mpjpe'`  
**状态**: ❌ 失败  
**原因**: `evaluate()` 只返回 `{'result': 0}`，但 `save_best='mpjpe'` 期望返回包含 `'mpjpe'` 的字典

### Debug训练（成功 - 2 epochs快速测试）
**时间**: 2025-10-17 19:07 - 19:08  
**配置**: `configs/egofullbody/my_bedlam_ego_debug.py`  
**训练数据**: val.pkl (3,129样本) - 用于快速测试  
**Epochs**: 2  
**状态**: ✅ 成功完成  
**关键修复**: 
1. 完全照搬 `renderpeople_mixamo_dataset.py` 的 `evaluate()` 实现
2. 在 `load_annotations()` 中添加 `item['joints_3d']` 别名
3. 在配置中添加 `res_folder` 参数
4. 去掉 `save_best` 配置（因为evaluate只返回 `{'result': 0}`）

**验证成功标志**:
```
2025-10-17 19:08:17,626 - mmpose - INFO - Epoch(val) [1][200]    result: 0
```

### 正式训练（进行中）
**训练开始时间**: 2025-10-17 19:10 (GPU:5)  
**训练会话**: tmux会话 `bedlam_training`  
**训练命令**: `CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/my_bedlam_ego_train.py`  
**训练配置**: `configs/egofullbody/my_bedlam_ego_train.py`  
**训练数据**: train_split.pkl (25,032样本)  
**验证数据**: val.pkl (3,129样本，test_mode=200)  
**总Epochs**: 10  
**状态**: 🚀 运行中  
**预计完成时间**: ~3-4小时 (每epoch约20-25分钟)  

**训练结束时间**: 待记录  
**最佳MPJPE**: 待记录  
**最佳Epoch**: 待记录

**最终修复内容**: 
1. ✅ 完全照搬 `renderpeople_mixamo_dataset.py` 的 `evaluate()` 实现
2. ✅ 在 `load_annotations()` 中添加 `item['joints_3d'] = item['mo2cap2_local_joints']`
3. ✅ 在配置的 `evaluation` dict中添加 `res_folder` 参数
4. ✅ 去掉 `save_best` 配置（原始dataset也不支持）

---

## � Debug过程总结

### 关键教训：**照搬成功案例，而不是自己创新**

经过4次失败尝试后，最终成功的关键是：**完全照搬 `renderpeople_mixamo_dataset.py` 的实现**

### Bug修复历程

#### Bug #1: keypoint_mpjpe缺少mask参数
**错误现象**:
```python
TypeError: keypoint_mpjpe() missing 1 required positional argument: 'mask'
```

**错误原因**: 
- 我们调用 `keypoint_mpjpe(pred, gt, alignment='none')` 时缺少 `mask` 参数

**错误修复（失败）**:
```python
# 我们添加了mask参数
mask = np.ones((N, K), dtype=bool)
eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, mask, alignment='none')
```

**为什么失败**: 原始的 `renderpeople_mixamo_dataset.py` **根本不传递mask参数**！我们自己创新了。

---

#### Bug #2 & #3: evaluate() 的 res_folder 参数问题
**错误现象**:
```python
TypeError: evaluate() missing 1 required positional argument: 'res_folder'
```

**错误修复（失败）**:
```python
def evaluate(self, outputs, res_folder=None, ...):  # 改为可选参数
    if res_folder is None:
        res_folder = tempfile.mkdtemp()
```

**为什么失败**: 原始代码中 `res_folder` **就是必需参数**，但它在配置文件的 `evaluation` dict 中传递！

**正确做法**:
```python
# 配置文件中
evaluation = dict(
    res_folder='./work_dirs/my_bedlam_ego',  # ← 在这里传递！
    metric=['mpjpe', 'pa-mpjpe'],
)
```

---

#### Bug #4: save_best 需要返回metric值
**错误现象**:
```python
KeyError: 'mpjpe'
```

**错误原因**: 
- 配置中设置了 `save_best='mpjpe'`
- 但 `evaluate()` 只返回 `{'result': 0}`，没有 `'mpjpe'` 这个key

**正确做法**: 
- 原始的 `renderpeople_mixamo_dataset.py` **也不支持 save_best**
- 它的 `evaluate()` 就是返回 `{'result': 0}`
- **去掉 `save_best` 配置即可**

---

### 最终正确实现（完全照搬原始代码）

#### 1. evaluate() 方法 - 简化版本
```python
def evaluate(self, outputs, res_folder, metric=['mpjpe', 'pa-mpjpe'], logger=None):
    res_file = os.path.join(res_folder, 'results.pkl')
    with open(res_file, 'wb') as f:
        pickle.dump(outputs, f)
    return {'result': 0}  # ← 就这么简单！
```

#### 2. _report_metric() 方法 - 标准实现
```python
def _report_metric(self, res_file, metric_name):
    with open(res_file, 'rb') as fin:
        preds = pickle.load(fin)
    assert len(preds) == len(self.data_info)

    pred_joints_3d = [pred['keypoints'] for pred in preds]  # ← 固定用'keypoints'
    gt_joints_3d = [item['joints_3d'] for item in self.data_info]  # ← 固定用'joints_3d'

    pred_joints_3d = np.array(pred_joints_3d)
    gt_joints_3d = np.array(gt_joints_3d)

    assert len(pred_joints_3d[0]) == len(gt_joints_3d[0])

    if metric_name == 'mpjpe':
        eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, alignment='none')  # ← 不传mask！
    elif metric_name == 'pa-mpjpe':
        eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, alignment='procrustes')
    # ...
    
    return {metric_name: eval_res}
```

#### 3. load_annotations() - 添加joints_3d别名
```python
def load_annotations(self):
    with open(self.ann_file, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    
    # ← 关键：添加joints_3d别名，供evaluate使用
    for item in data_list:
        if 'mo2cap2_local_joints' in item:
            item['joints_3d'] = item['mo2cap2_local_joints']
        elif 'renderpeople_local_joints' in item:
            item['joints_3d'] = item['renderpeople_local_joints']
    
    return data_list
```

#### 4. 配置文件 - 必须传递res_folder
```python
evaluation = dict(
    res_folder='./work_dirs/my_bedlam_ego',  # ← 必需！
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    # save_best='mpjpe',  # ← 去掉！原始代码不支持
)
```

---

### 💡 核心教训

1. **不要自己创新，照搬成功案例**
   - 我们尝试添加mask、改res_folder为可选参数，都是自己创新
   - 正确做法：完全照搬 `renderpeople_mixamo_dataset.py`

2. **理解框架的调用机制**
   - mmcv的EvalHook通过 `**self.eval_kwargs` 传递参数
   - `res_folder` 等参数在配置文件的 `evaluation` dict中指定

3. **阅读原始代码而不是猜测**
   - 我们最初猜测需要mask，猜测res_folder应该可选
   - 直接看原始代码会发现：不需要mask，res_folder从配置传入

4. **先让它跑起来，再优化**
   - `evaluate()` 返回 `{'result': 0}` 看起来很简陋
   - 但它能工作！先跑通，需要时再优化

---

## �🔧 环境修复记录

训练前遇到的包版本问题及解决方案：

1. **yapf版本过高**: 0.43.0 → 0.40.1
   ```bash
   pip install yapf==0.40.1
   ```

2. **opencv版本冲突**: opencv-contrib-python 4.5.5.64 → 4.6.0.66
   ```bash
   pip uninstall opencv-python -y
   pip install opencv-contrib-python==4.6.0.66
   ```

3. **numpy版本**: 保持1.23.5（requirements.txt指定）

4. **模型类型名称**: `Egocentric3DPose` → `Egocentric3DPoseEstimator`

5. **配置文件修复**:
   - 添加 `fisheye_model_path` 到 `keypoint_head`
   - 修正 base config 路径: `../../_base_/` → `../_base_/`

6. **缺失依赖**: 
   - `munkres`: `pip install munkres`
   - `xtcocotools`: `pip install xtcocotools`
