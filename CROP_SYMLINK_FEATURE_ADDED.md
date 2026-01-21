# Crop版本符号链接功能说明

## 修改内容

已为crop版本预处理脚本 `preprocess_bedlam_dual_with_bbox_with_dual_2D_crop.py` 添加符号链接功能，与非crop版本保持一致。

## 关键特性

### 1. 目录结构
- **Ego view**: `data/bedlam_dual/images_ego` (与非crop版本共享)
- **3rd view (Crop)**: `data/bedlam_dual/images_3rd_crop` (⭐ 专用目录，避免冲突)

### 2. 文件命名
- 符号链接文件名格式: `{dataset_name}_{original_filename}`
- 例如: 
  - `highbmi_5000_seq_000123_frame_0001_ego.png`
  - `rp_full_seq_1000_seq_002456_frame_0050_3rd.png`

### 3. 冲突避免
- **Crop版本**: 3rd view链接存储在 `images_3rd_crop/`
- **非Crop版本**: 3rd view链接存储在 `images_3rd/`
- 两者可以同时运行，不会产生文件名冲突

## 使用方法

### 命令行参数
```bash
--symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual
```

### 完整示例 (highbmi数据集)
```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd_crop \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl data/bedlam_dual/annotations/bedlam_dual_highbmi_cropped_0115.pkl \
  --use_cropped_3rd \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual \
  --resume
```

### 完整示例 (rp_full_seq数据集)
```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop.py \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --smplx_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/rp_full_seq_1000/be_seq_rp_full_seq.csv \
  --output_pkl data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_0115.pkl \
  --use_cropped_3rd \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual \
  --resume
```

## 执行脚本更新

已更新 `scripts/dataset_preprocess/run_bedlam_dual_preprocess_cropped.sh`，两个数据集处理命令都添加了：
```bash
--symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual
```

## 代码修改位置

### 1. scan_image_pairs() 函数 (Line ~1545)
- 修改目标目录为 `images_3rd_crop`
- 更新文档字符串说明差异

### 2. 参数定义 (Line ~2892)
- 更新help文本，说明创建 `images_3rd_crop` 目录

### 3. 执行脚本
- `run_bedlam_dual_preprocess_cropped.sh`: 添加 `--symlink_root` 参数

## 验证检查点

✅ 语法检查通过
✅ 目录名称正确 (images_3rd_crop)
✅ 执行脚本已更新
✅ 文档字符串已更新

## 优势

1. **无冲突**: Crop和非Crop版本可同时运行
2. **规整**: 文件结构清晰，易于管理
3. **追溯**: 文件名包含数据集名称，方便追溯来源
4. **一致**: 与非Crop版本功能保持一致

## 目录结构示例

```
data/bedlam_dual/
├── images_ego/                    # Ego view (共享)
│   ├── highbmi_5000_seq_000000_frame_0001_ego.png -> ...
│   ├── rp_full_seq_1000_seq_000000_frame_0001_ego.png -> ...
│   └── ...
├── images_3rd/                    # 3rd view (非Crop版本)
│   ├── highbmi_5000_seq_000000_frame_0001_3rd.png -> ...
│   ├── rp_full_seq_1000_seq_000000_frame_0001_3rd.png -> ...
│   └── ...
└── images_3rd_crop/               # 3rd view (Crop版本) ⭐
    ├── highbmi_5000_seq_000000_frame_0001_3rd.png -> ...
    ├── rp_full_seq_1000_seq_000000_frame_0001_3rd.png -> ...
    └── ...
```

## 下一步

1. 运行测试验证符号链接创建正确
2. 执行完整数据集处理
3. 检查PKL文件中路径是否包含正确前缀

