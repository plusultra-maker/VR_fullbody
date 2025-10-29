# Bbox检测失败案例处理指南

## 数据字段说明

处理后的PKL文件中，每条数据包含以下bbox相关字段：

```python
{
    'bbox_3rd': [x, y, w, h],           # 处理后的bbox (XYWH格式)
    'bbox_3rd_raw': [x1, y1, x2, y2, score] or None,  # 原始检测结果 (XYXY格式)
    'bbox_detection_failed': bool,       # 是否检测失败
    'bbox_failure_reason': str or None,  # 失败原因
    ...
}
```

### 失败标记

- **bbox_detection_failed**: 布尔值
  - `False`: 成功检测到person bbox
  - `True`: 检测失败，使用整张图像作为fallback

- **bbox_failure_reason**: 字符串（仅当检测失败时）
  - `'no_detection'`: 检测器未检测到任何person
  - `'low_confidence'`: 检测到person但置信度低于阈值
  - `'img_read_error'`: 图像文件读取失败
  - `'inference_error'`: 检测器推理过程异常

## 训练时过滤失败案例

### 方法1: 在Dataset中过滤

修改 `mmpose/datasets/bedlam_dual_view_dataset.py`:

```python
class BedlamDualViewDataset(BaseDataset):
    def __init__(self, 
                 ann_file,
                 filter_failed_bbox=True,  # 新增参数
                 **kwargs):
        self.filter_failed_bbox = filter_failed_bbox
        super().__init__(ann_file=ann_file, **kwargs)
    
    def load_data_list(self):
        with open(self.ann_file, 'rb') as f:
            data = pickle.load(f)
        
        data_list = data['data_list']
        
        # 过滤检测失败的样本
        if self.filter_failed_bbox:
            original_len = len(data_list)
            data_list = [
                item for item in data_list 
                if not item.get('bbox_detection_failed', False)
            ]
            filtered_len = original_len - len(data_list)
            print(f"过滤了 {filtered_len} 个bbox检测失败的样本 ({filtered_len/original_len*100:.2f}%)")
        
        return data_list
```

### 方法2: 在Config中配置

在训练配置文件中（如 `configs/egofullbody/bedlam_dual_view_train.py`）:

```python
train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    dataset=dict(
        type='BedlamDualViewDataset',
        ann_file='data/bedlam_dual/annotations/train_with_bbox.pkl',
        filter_failed_bbox=True,  # 启用过滤
        pipeline=train_pipeline,
    )
)
```

### 方法3: 预处理时直接剔除

创建一个clean版本的PKL文件：

```python
#!/usr/bin/env python3
import pickle

input_pkl = 'data/bedlam_dual/annotations/train_with_bbox.pkl'
output_pkl = 'data/bedlam_dual/annotations/train_with_bbox_clean.pkl'

with open(input_pkl, 'rb') as f:
    data = pickle.load(f)

original_len = len(data['data_list'])

# 只保留检测成功的样本
data['data_list'] = [
    item for item in data['data_list']
    if not item.get('bbox_detection_failed', False)
]

filtered_len = original_len - len(data['data_list'])

print(f"原始样本数: {original_len}")
print(f"过滤样本数: {filtered_len} ({filtered_len/original_len*100:.2f}%)")
print(f"剩余样本数: {len(data['data_list'])}")

with open(output_pkl, 'wb') as f:
    pickle.dump(data, f)

print(f"Clean PKL已保存: {output_pkl}")
```

## 失败案例分析

### 查看失败案例列表

失败案例列表保存在 `*_failed_cases.txt` 文件中：

```bash
cat data/bedlam_dual/annotations/train_with_bbox_failed_cases.txt
```

### 统计失败原因

```python
import pickle

with open('data/bedlam_dual/annotations/train_with_bbox.pkl', 'rb') as f:
    data = pickle.load(f)

reasons = {}
for item in data['data_list']:
    if item.get('bbox_detection_failed', False):
        reason = item.get('bbox_failure_reason', 'unknown')
        reasons[reason] = reasons.get(reason, 0) + 1

print("失败原因统计:")
for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
    print(f"  {reason}: {count}")
```

### 可视化失败案例

使用提供的可视化脚本：

```bash
python scripts/dataset_preprocess/visualize_failed_bbox.py \
    data/bedlam_dual/images_3rd/<失败的图像>.png
```

## 建议策略

### 对于训练集 (train.pkl)

**推荐**: 保留失败案例，使用整张图像作为bbox
- 理由: 失败案例通常是人物遮挡、姿态极端等困难样本，有助于提高模型鲁棒性
- 实现: 设置 `filter_failed_bbox=False`

### 对于验证集 (val.pkl)

**推荐**: 过滤失败案例
- 理由: 验证集用于评估模型性能，应该是高质量的标注
- 实现: 设置 `filter_failed_bbox=True`

### 对于测试集 (test.pkl)

**推荐**: 根据评估目标决定
- 如果评估一般场景: 过滤失败案例
- 如果评估极端场景鲁棒性: 保留失败案例

## 示例配置

```python
# configs/egofullbody/bedlam_dual_view_train.py

train_dataloader = dict(
    dataset=dict(
        ann_file='data/bedlam_dual/annotations/train_with_bbox.pkl',
        filter_failed_bbox=False,  # 训练集保留所有样本
    )
)

val_dataloader = dict(
    dataset=dict(
        ann_file='data/bedlam_dual/annotations/val_with_bbox.pkl',
        filter_failed_bbox=True,   # 验证集过滤失败样本
    )
)

test_dataloader = dict(
    dataset=dict(
        ann_file='data/bedlam_dual/annotations/test_with_bbox.pkl',
        filter_failed_bbox=True,   # 测试集过滤失败样本
    )
)
```

## 预期失败率

根据初步测试（前1000个样本）：
- **成功率**: 99.2%
- **失败率**: 0.8%
- **主要失败原因**: 未检测到person (可能是极端遮挡、极端姿态、特殊场景)

对于25032个训练样本，预计有约200个失败案例，这是可接受的范围。
