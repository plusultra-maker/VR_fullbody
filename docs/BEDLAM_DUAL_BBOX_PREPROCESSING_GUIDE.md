# BEDLAM双视角数据预处理 - Bbox版本使用指南

## 📋 概述

这个增强版预处理脚本在原有的BEDLAM双视角数据预处理基础上，添加了**bbox预计算功能**，使用MMDetection检测器为3rd view图片检测人物bounding box，并应用SMPLer-X风格的bbox处理流程。

## 🆕 新增功能

1. **Bbox预计算**：使用Faster R-CNN检测3rd view图片中的人物
2. **SMPLer-X风格处理**：
   - 边界检查（sanitization）
   - 保持宽高比（aspect ratio = 192/256 = 0.75）
   - 扩展bbox（默认1.25倍）
3. **质量评估**：自动评估bbox质量并生成统计信息
4. **失败处理**：检测失败时自动使用整图作为fallback
5. **可视化支持**：可选生成bbox可视化结果

## 📦 输出PKL格式

每个数据项现在包含：

```python
{
    'pov_img_path': 'seq_000000_frame_0002_ego.png',
    '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
    
    # 新增：Bbox相关数据
    'bbox_3rd': [x, y, w, h],              # 处理后的bbox (XYWH格式)
    'bbox_3rd_raw': [x1, y1, x2, y2, score], # 原始检测结果 (XYXY + score)
    'bbox_quality': 0.85,                   # bbox质量分数 (0-1)
    
    # 原有字段
    'depth_path': None,
    'seg_path': None,
    'mo2cap2_local_joints': (15, 3),
    'renderpeople_local_joints': (55, 3),
    'smplx_params': {...}
}
```

## 🚀 使用方法

### 前置准备

1. **下载MMDetection检测器权重**：

```bash
# 创建目录
mkdir -p pretrained_models/mmdet

# 下载Faster R-CNN权重
cd pretrained_models/mmdet
wget https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
```

2. **确保已安装依赖**：

```bash
conda activate VR_egowholemocap
pip install mmdet mmcv
```

### 基本用法

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir /path/to/image_part1_0_499_pov \
    --third_img_dir /path/to/image_part1_0_499_3rd_flat \
    --smplx_dir /path/to/image_part1_0_499_gt_npz \
    --smplx_model_dir /path/to/human_models/smplx \
    --output_pkl data/bedlam_dual/train_with_bbox.pkl
```

### 完整示例

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_pov \
    --third_img_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_3rd_flat \
    --smplx_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models/smplx \
    --output_pkl data/bedlam_dual/train_with_bbox.pkl \
    --conf_thr 0.5 \
    --bbox_ratio 1.25 \
    --visualize \
    --vis_output_dir ./bbox_visualizations
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--pov_img_dir` | POV图片目录 | 必需 |
| `--third_img_dir` | 3rd图片目录 | 必需 |
| `--smplx_dir` | SMPLX标注目录 | 必需 |
| `--smplx_model_dir` | SMPLX模型目录 | 必需 |
| `--output_pkl` | 输出PKL路径 | 必需 |
| `--det_config` | 检测器配置文件 | 自动使用Faster R-CNN |
| `--det_checkpoint` | 检测器权重文件 | 自动查找 |
| `--conf_thr` | 检测置信度阈值 | 0.5 |
| `--bbox_ratio` | Bbox扩展比例 | 1.25 |
| `--cpu` | 使用CPU而非GPU | False |
| `--visualize` | 生成bbox可视化 | False |
| `--vis_output_dir` | 可视化输出目录 | ./bbox_visualizations |

## 🔍 验证PKL文件

使用增强版验证脚本检查生成的PKL文件：

```bash
python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
    --pkl_file data/bedlam_dual/train_with_bbox.pkl \
    --img_pov_dir /path/to/image_part1_0_499_pov \
    --img_3rd_dir /path/to/image_part1_0_499_3rd_flat \
    --visualize \
    --vis_output_dir ./bbox_verify_vis
```

验证内容包括：
- ✅ 文件加载正常
- ✅ 数据格式正确
- ✅ Bbox数据有效
- ✅ SMPLX参数维度正确
- ✅ 图片路径存在
- 📊 Bbox质量统计
- 🎨 可视化bbox（可选）

## 📊 Bbox质量评估标准

质量分数范围：0.0 - 1.0

| 分数范围 | 质量等级 | 说明 |
|---------|---------|------|
| ≥ 0.8 | 高质量 | Bbox准确，位置中心 |
| 0.5 - 0.8 | 中等质量 | Bbox可用，略有偏移 |
| < 0.5 | 低质量 | Bbox偏离严重或太大/太小 |
| 0.0 | 检测失败 | 使用整图作为fallback |

评估因素：
1. **尺寸检查**：bbox宽度和高度需≥50像素
2. **面积比例**：bbox面积不应超过图像的90%
3. **位置中心性**：越靠近图像中心得分越高

## 🎨 Bbox可视化说明

使用`--visualize`参数会生成可视化图片（前100张）：

- **红色框**：原始检测结果（XYXY格式 + 置信度）
- **绿色框**：处理后的bbox（XYWH格式 + 质量分数）

可视化帮助你：
1. 检查检测器是否正确识别人物
2. 验证bbox处理流程是否合理
3. 发现潜在的数据质量问题

## 🔧 自定义检测器

如果你想使用其他检测器（如YOLOX），可以指定配置文件：

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    ... \
    --det_config /path/to/yolox_config.py \
    --det_checkpoint /path/to/yolox_weights.pth
```

推荐检测器：
- **Faster R-CNN**（默认）：平衡速度和精度
- **YOLOX**：更快，适合大规模数据
- **Cascade R-CNN**：更高精度，但较慢

## 🚨 常见问题

### Q1: 检测器权重文件找不到

**错误**：
```
❌ Error: Detector checkpoint not found: pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
```

**解决**：
```bash
mkdir -p pretrained_models/mmdet
cd pretrained_models/mmdet
wget https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
```

### Q2: 很多图片检测失败

**现象**：
```
Bbox detection failed: 150 frames (used full image)
```

**原因**：
- 图片质量差
- 人物太小或被遮挡
- 置信度阈值太高

**解决**：
1. 降低置信度阈值：`--conf_thr 0.3`
2. 使用更强的检测器（Cascade R-CNN）
3. 检查是否是合理的失败（如果确实没有明显人物）

### Q3: Bbox质量普遍偏低

**现象**：
```
平均质量: 0.45
低质量 (<0.5): 60%
```

**原因**：
- 检测位置偏离中心
- Bbox太大或太小
- 数据集本身的特点

**解决**：
1. 调整bbox扩展比例：`--bbox_ratio 1.5`（增大）或`1.0`（减小）
2. 使用可视化检查实际情况：`--visualize`
3. 如果bbox实际可用，低质量分数可以接受

### Q4: 处理速度太慢

**优化方法**：
1. 使用GPU：确保没有`--cpu`参数
2. 使用更快的检测器：YOLOX
3. 批量处理（需修改代码支持）
4. 多GPU并行（高级用法）

## 📁 完整工作流程

### Step 1: 准备数据

```bash
# 确保数据结构正确
/mnt/data/bedlam/images/gendered_0_499/
├── image_part1_0_499_pov/         # POV图片
│   ├── seq_000000_frame_0002_ego.png
│   └── ...
├── image_part1_0_499_3rd_flat/    # 3rd图片
│   ├── seq_000000_frame_0002_3rd.png
│   └── ...
└── image_part1_0_499_gt_npz/      # SMPLX标注
    ├── seq_000000.npz
    └── ...
```

### Step 2: 下载检测器权重

```bash
mkdir -p pretrained_models/mmdet
cd pretrained_models/mmdet
wget https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
cd ../..
```

### Step 3: 运行预处理（含可视化）

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_pov \
    --third_img_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_3rd_flat \
    --smplx_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_gt_npz \
    --smplx_model_dir human_models/smplx \
    --output_pkl data/bedlam_dual/train_with_bbox.pkl \
    --visualize \
    --vis_output_dir ./bbox_visualizations
```

### Step 4: 验证PKL文件

```bash
python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
    --pkl_file data/bedlam_dual/train_with_bbox.pkl \
    --img_pov_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_pov \
    --img_3rd_dir /mnt/data/bedlam/images/gendered_0_499/image_part1_0_499_3rd_flat \
    --visualize
```

### Step 5: 检查可视化结果

```bash
# 查看bbox检测质量
ls -lh bbox_visualizations/
# 用图片查看器检查前几张
```

### Step 6: 用于训练

在你的训练配置中使用新的PKL文件：

```python
# configs/egofullbody/bedlam_dual_xxx.py
train_data = dict(
    type='BEDLAMDualDataset',
    data_path='data/bedlam_dual/train_with_bbox.pkl',
    pov_img_dir='...',
    third_img_dir='...',
    # bbox会从PKL中自动加载
)
```

## 🔬 技术细节

### Bbox处理流程

```python
# 1. 检测 (MMDetection)
bbox_raw = detect_person_bbox(detector, img_path)
# → [x1, y1, x2, y2, score] (XYXY格式)

# 2. 格式转换
bbox_xywh = xyxy_to_xywh(bbox_raw)
# → [x, y, w, h] (XYWH格式)

# 3. SMPLer-X风格处理
bbox_processed = process_bbox(bbox_xywh, img_w, img_h, ratio=1.25)
# → 边界检查 + 宽高比调整 + 扩展
```

### SMPLer-X Bbox处理三步骤

```python
def process_bbox(bbox, img_width, img_height, ratio=1.25):
    # Step 1: 边界检查
    bbox = sanitize_bbox(bbox, img_width, img_height)
    
    # Step 2: 保持宽高比 (0.75 = 192/256)
    aspect_ratio = 192 / 256
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    
    # Step 3: 扩展bbox (1.25倍)
    bbox[2] = w * ratio
    bbox[3] = h * ratio
    
    return bbox
```

### 与训练集成

在Dataset的`__getitem__`方法中：

```python
def __getitem__(self, idx):
    data = self.data_list[idx]
    
    # 加载图片
    img_3rd = load_img(data['3rd_img_path'])
    
    # 使用预计算的bbox
    bbox = data['bbox_3rd']  # [x, y, w, h]
    
    # Crop图片
    img_cropped = crop_image(img_3rd, bbox)
    
    # ... 后续处理
```

## 📚 参考文档

- SMPLer-X Bbox处理文档：`BBOX_PROCESSING_DOCUMENTATION.md`
- 快速参考指南：`BBOX_QUICK_REFERENCE.md`
- 原始预处理脚本：`scripts/dataset_preprocess/preprocess_bedlam_dual_data.py`

## 📝 更新日志

**v1.0** (2025-10-21)
- ✅ 添加bbox预计算功能
- ✅ 集成MMDetection Faster R-CNN
- ✅ 实现SMPLer-X风格bbox处理
- ✅ 添加bbox质量评估
- ✅ 支持可视化
- ✅ 增强验证脚本

---

**作者**: Boyang (基于SMPLer-X bbox处理流程)  
**日期**: 2025-10-21  
**版本**: 1.0
