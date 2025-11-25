# BEDLAM Dual-View数据预处理脚本（含Body + Hand Bbox）使用指南

## 📋 概述

这个脚本扩展了原有的数据预处理功能，添加了手部bbox检测：

### 新增功能

1. **手部bbox检测**（使用HRNet + Faster R-CNN）
   - 检测POV和3rd view的左右手bbox
   - 每只手独立检测和记录
   - 标记缺失的手部（遮挡或检测失败）

2. **Body bbox缺失标记**
   - 添加了`bbox_3rd_missing`字段
   - 记录body bbox是否检测失败

### 输出PKL格式

```python
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            
            # Body bbox (3rd view only)
            'bbox_3rd': [x, y, w, h],  # XYWH格式
            'bbox_3rd_raw': [x1, y1, x2, y2, score],  # XYXY格式
            'bbox_quality': float,
            'bbox_3rd_missing': bool,  # ⭐ NEW
            
            # Hand bbox (POV view) ⭐ NEW
            'hand_bbox_pov_left': [x1, y1, x2, y2, score] or None,
            'hand_bbox_pov_right': [x1, y1, x2, y2, score] or None,
            'hand_bbox_pov_left_missing': bool,
            'hand_bbox_pov_right_missing': bool,
            
            # Hand bbox (3rd view) ⭐ NEW
            'hand_bbox_3rd_left': [x1, y1, x2, y2, score] or None,
            'hand_bbox_3rd_right': [x1, y1, x2, y2, score] or None,
            'hand_bbox_3rd_left_missing': bool,
            'hand_bbox_3rd_right_missing': bool,
            
            # ... 其他字段保持不变
        }
    ]
}
```

## 🚀 使用方法

### 1. 基本用法（不启用手部检测）

与原脚本兼容，手部bbox字段将全部为None：

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_body_hand_bbox.py \
  --pov_img_dir /path/to/pov_images \
  --third_img_dir /path/to/third_images \
  --smplx_dir /path/to/smplx_npz \
  --smplx_model_dir /path/to/smplx_models \
  --csv_path /path/to/yaw_csv \
  --output_pkl output.pkl \
  --det_config /path/to/mmdet_config.py \
  --det_checkpoint /path/to/mmdet_checkpoint.pth \
  --batch_size 8
```

### 2. 启用手部bbox检测

添加`--enable_hand_bbox`参数：

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_body_hand_bbox.py \
  --pov_img_dir /path/to/pov_images \
  --third_img_dir /path/to/third_images \
  --smplx_dir /path/to/smplx_npz \
  --smplx_model_dir /path/to/smplx_models \
  --csv_path /path/to/yaw_csv \
  --output_pkl output.pkl \
  --det_config /path/to/mmdet_config.py \
  --det_checkpoint /path/to/mmdet_checkpoint.pth \
  --enable_hand_bbox \
  --hand_conf_thr 0.3 \
  --batch_size 8
```

### 3. 测试手部检测功能

运行测试脚本验证手部检测器是否正常工作：

```bash
python test_hand_bbox_detection.py
```

这将：
- 初始化RTMPose手部检测器
- 测试几张示例图片
- 保存可视化结果到`output/hand_bbox_test/`

## 📊 参数说明

### 新增参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--enable_hand_bbox` | flag | False | 启用手部bbox检测 |
| `--hand_conf_thr` | float | 0.5 | 手部检测置信度阈值 |

### 原有参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--conf_thr` | float | 0.5 | Body检测置信度阈值 |
| `--batch_size` | int | 1 | Bbox检测批量大小（建议8-16） |
| `--resume` | flag | False | 断点续传 |

## 💡 技术细节

### HRNet手部检测器

- **检测模型**: Faster R-CNN (COCO预训练)
- **姿态模型**: HRNet-w32 (Hand5数据集训练)
- **输入尺寸**: 256x256
- **版本要求**: mmpose 0.29, mmdet 2.x

### 缺失标记逻辑

手部bbox可能缺失的情况：
1. 遮挡（手在身体后面或物体遮挡）
2. 图像裁剪（手不在画面内）
3. 检测失败（置信度低于阈值）

Body bbox可能缺失的情况：
1. 检测失败（返回None）
2. 使用整图作为fallback

### 性能考虑

- **Body bbox**: 批量检测（batch_size=8-16），GPU加速
- **Hand bbox**: 逐张检测（RTMPose批量推理不稳定）
- **估计时间**: ~190K图片，启用手部检测约需要：
  - Body: ~2小时（批量）
  - Hand: ~10-15小时（逐张，2个view）

## 🔍 验证输出

### 检查PKL文件

```python
import pickle
import numpy as np

with open('output.pkl', 'rb') as f:
    data = pickle.load(f)

sample = data['data_list'][0]

# 检查hand bbox字段
print("POV view:")
print(f"  Left hand: {sample['hand_bbox_pov_left']}")
print(f"  Left missing: {sample['hand_bbox_pov_left_missing']}")
print(f"  Right hand: {sample['hand_bbox_pov_right']}")
print(f"  Right missing: {sample['hand_bbox_pov_right_missing']}")

print("\n3rd view:")
print(f"  Left hand: {sample['hand_bbox_3rd_left']}")
print(f"  Left missing: {sample['hand_bbox_3rd_left_missing']}")
print(f"  Right hand: {sample['hand_bbox_3rd_right']}")
print(f"  Right missing: {sample['hand_bbox_3rd_right_missing']}")

print("\nBody bbox:")
print(f"  Bbox: {sample['bbox_3rd']}")
print(f"  Missing: {sample['bbox_3rd_missing']}")
```

### 统计缺失率

```python
total = len(data['data_list'])

pov_left_missing = sum(s['hand_bbox_pov_left_missing'] for s in data['data_list'])
pov_right_missing = sum(s['hand_bbox_pov_right_missing'] for s in data['data_list'])
third_left_missing = sum(s['hand_bbox_3rd_left_missing'] for s in data['data_list'])
third_right_missing = sum(s['hand_bbox_3rd_right_missing'] for s in data['data_list'])
body_missing = sum(s['bbox_3rd_missing'] for s in data['data_list'])

print(f"Total samples: {total}")
print(f"\nMissing rates:")
print(f"  POV left hand: {pov_left_missing/total*100:.1f}%")
print(f"  POV right hand: {pov_right_missing/total*100:.1f}%")
print(f"  3rd left hand: {third_left_missing/total*100:.1f}%")
print(f"  3rd right hand: {third_right_missing/total*100:.1f}%")
print(f"  Body bbox: {body_missing/total*100:.1f}%")
```

## 🐛 故障排除

### 1. HRNet初始化失败

```bash
pip install mmpose==0.29.0
pip install mmdet
pip install mmcv-full
```

### 2. 配置文件找不到

确保你在mmpose仓库目录下运行，或者修改脚本中的配置文件路径为绝对路径。

### 3. 检测速度太慢

- 确保使用GPU: `--gpu_id 0`
- 手部检测本身就较慢（逐张处理）
- 可以考虑多卡并行处理不同sequence

### 3. 内存不足

- 减小batch_size
- 手部检测器会自动下载模型（~50MB）

## 📝 示例脚本

完整示例请参考：
- `scripts/dataset_preprocess/run_bedlam_dual_preprocess_with_hand_bbox.sh`
- `test_hand_bbox_detection.py`

## ⚠️ 注意事项

1. **向后兼容**: 如果不使用`--enable_hand_bbox`，输出格式与原脚本兼容
2. **缺失标记**: 训练时应该跳过missing=True的手部bbox
3. **左右手区分**: 基于检测器的label（16/17）或bbox位置判断
4. **性能**: 手部检测会显著增加处理时间（约5-8倍）

## 🔗 相关文档

- [HRNet手部检测文档](docs/hand_mmdet.md)
- [MMPose 0.29文档](https://mmpose.readthedocs.io/en/v0.29.0/)
- [Hand5数据集](https://github.com/microsoft/hand-joint-detection)
