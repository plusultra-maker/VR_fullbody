# BEDLAM Dual-View数据集分割说明

## 脚本功能

`split_bedlam_dual_dataset.py` 支持两种分割模式：

### 模式1：基于Baseline对齐分割

当提供`--baseline_train_pkl`和`--baseline_val_pkl`参数时，脚本会：
- 从baseline的train.pkl和val.pkl中提取序列ID
- 按照相同的序列分组来分割dual view数据
- 确保dual view的train/val与baseline完全对齐

**用法：**
```bash
python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
  --input_pkl data/bedlam_dual/annotations/bedlam_dual_highbmi_full_with_global.pkl \
  --baseline_train_pkl data/my_bedlam_ego/annotations/train.pkl \
  --baseline_val_pkl data/my_bedlam_ego/annotations/val.pkl \
  --output_dir data/bedlam_dual/annotations_with_global/
```

或使用快捷脚本：
```bash
./scripts/dataset_preprocess/run_dual_split_from_baseline.sh
```

### 模式2：直接按序列分割

当不提供baseline参数时，脚本会：
- 从dual view数据中提取所有序列
- 随机打乱序列顺序
- 按照`--train_ratio`比例分配序列到train/val
- 保持每个序列的完整性（同一序列的帧在同一集合中）

**用法：**
```bash
python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
  --input_pkl data/bedlam_dual/annotations/bedlam_dual_highbmi_full_with_global.pkl \
  --output_dir data/bedlam_dual/annotations_with_global/ \
  --train_ratio 0.9 \
  --seed 42
```

或使用快捷脚本：
```bash
./scripts/dataset_preprocess/run_dual_split_direct.sh
```

## 参数说明

| 参数 | 必需 | 默认值 | 说明 |
|------|------|--------|------|
| `--input_pkl` | ✅ | - | 输入的完整PKL文件路径 |
| `--output_dir` | ✅ | - | 输出目录（会生成train.pkl和val.pkl） |
| `--baseline_train_pkl` | ❌ | None | Baseline训练集PKL（模式1） |
| `--baseline_val_pkl` | ❌ | None | Baseline验证集PKL（模式1） |
| `--train_ratio` | ❌ | 0.9 | 训练集比例（模式2） |
| `--seed` | ❌ | 42 | 随机种子（模式2） |

## 快捷脚本

### run_dual_split_from_baseline.sh
- 用于模式1：基于baseline对齐分割
- 需要编辑脚本修改baseline路径

### run_dual_split_direct.sh  
- 用于模式2：直接按序列分割
- 默认使用90/10分割比例

## 输出

两种模式都会在`--output_dir`生成：
- `train.pkl`: 训练集数据
- `val.pkl`: 验证集数据

输出格式与输入PKL相同：
```python
{
    'data_list': [
        {
            'pov_img_path': 'seq_XXXXXX_frame_YYYY_ego.png',
            'third_img_path': 'seq_XXXXXX_frame_YYYY_3rd.png',
            'smplx_params': {...},
            ...
        },
        ...
    ]
}
```

## 注意事项

1. **序列完整性**：两种模式都保证同一序列的所有帧在同一个集合（train或val）中
2. **随机性**：模式2可通过`--seed`参数控制随机性，确保结果可复现
3. **对齐性**：模式1确保与baseline完全对齐，适合对比实验
4. **灵活性**：模式2不依赖baseline，适合独立训练或数据集扩展
