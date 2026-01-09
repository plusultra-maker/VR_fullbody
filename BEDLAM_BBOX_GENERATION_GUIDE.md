# BEDLAM 3rd View Bbox Generation & Local Environment Setup Guide

本文档旨在指导如何在本地机器上配置环境，并运行 `generate_bbox_for_3rd_view.py` 脚本，以便预先计算 BEDLAM 数据集 3rd view 图像的人物 Bbox。

## 1. 本地环境配置

为了运行 Bbox 检测脚本，需要在本地安装 PyTorch 和 MMDetection (2.x版本)。

### 1.1 创建 Conda 环境

建议创建一个新的 Conda 环境：

```bash
conda create -n bedlam_bbox python=3.9
conda activate bedlam_bbox
```

### 1.2 安装 PyTorch

根据你的本地 CUDA 版本安装 PyTorch (推荐 1.13.1 或类似版本，但也支持更新的版本，只要 MMCV 兼容即可)。

**示例 (CUDA 11.7):**
```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
```
(具体安装命令请参考 [PyTorch 官网](https://pytorch.org/get-started/previous-versions/))

### 1.3 安装 MMDetection 依赖 (MMCV-Full)

我们需要安装 `mmcv-full` (注意不是 mmcv)。版本需要与 MMDetection 2.x 兼容。推荐使用 `openmim` 安装，它可以自动处理依赖关系。

By `pip`:
```bash
pip install -U openmim
mim install "mmcv-full>=1.7.0,<1.8.0"
```

或者手动安装指定版本 (与服务器一致的环境 `mmcv-full==1.7.1`):
```bash
pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
```
*(注意替换 URL 中的 cu117 和 torch1.13.0 为你的实际版本)*

### 1.4 安装 MMDetection

安装 MMDetection 2.x 版本 (例如 2.28.2)：

```bash
pip install mmdet==2.28.2
```

### 1.5 其他依赖

```bash
pip install opencv-python tqdm numpy
```

## 2. 准备模型权重

脚本需要 Faster R-CNN 的配置文件和预训练权重。

1.  **配置文件**: 脚本目录下已包含 `mmdet` 的配置文件，或者我们可以直接使用 MMDetection 包自带的配置。但为了方便，建议下载以下配置文件到本地：
    *   [faster_rcnn_r50_fpn_1x_coco.py](https://github.com/open-mmlab/mmdetection/blob/v2.28.2/configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco.py)
    *   或者直接使用脚本中提供的路径（如果本地克隆了相应的 repo）。如果是独立运行，你需要将 config 文件下载到本地。
    *   *简单方法*: 安装 mmdet 后，config 文件通常在 `python site-packages/mmdet/.mim/configs/...` 下，但最稳妥是手动建一个 `config/faster_rcnn_r50_fpn_1x_coco.py`。

    **推荐**: 在本地项目根目录创建一个 `models` 文件夹。

2.  **权重文件**: 下载官方预训练权重：
    *   URL: [faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth)
    *   保存为 `models/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth`

## 3. 运行脚本

可以使用提供的 Python 脚本 `generate_bbox_for_3rd_view.py`。

### 3.1 脚本参数说明

*   `--third_img_dir`: 包含图片的文件夹路径 (脚本会自动递归搜索 .png, .jpg)。
*   `--output_pkl`: 结果保存的 .pkl 文件路径。
*   `--det_config`: MMDetection 配置文件路径。
*   `--det_checkpoint`: 权重文件路径。
*   `--batch_size`: 批处理大小 (显存足够推荐 16 或 32，本地若显存小可设为 4 或 8)。
*   `--visualize`: 是否保存可视化的 bbox 结果 (用于检查)。
*   `--max_images`: (可选) 调试用，只处理前 N 张图片。

### 3.2 运行示例

假设目录结构如下：
```
.
├── generate_bbox_for_3rd_view.py
├── images
│   └── rp_seq_3rd
│       └── ...
├── models
│   ├── faster_rcnn_r50_fpn_1x_coco.py
│   └── faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
└── output
```

命令：

```bash
python generate_bbox_for_3rd_view.py \
  --third_img_dir ./images/rp_seq_3rd \
  --output_pkl ./output/rp_seq_3rd_bbox.pkl \
  --det_config ./models/faster_rcnn_r50_fpn_1x_coco.py \
  --det_checkpoint ./models/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 8 \
  --bbox_ratio 1.5 \
  --visualize \
  --vis_output_dir ./output/vis_check
```

## 4. 输出格式与后续使用

生成的 PKL 文件是一个 Python 字典，格式如下：

```python
{
    'relative/path/to/image.png': {
        'bbox': [x, y, w, h],       # 处理后的 Bbox (已扩展, xywh格式)
        'bbox_raw': [x1, y1, x2, y2, score], # 原始检测结果 (xyxy格式)
        'img_shape': (w, h)         # 图像原始尺寸
    },
    ...
}
```

### 如何加载和裁剪

在你的后续处理脚本中，可以这样读取和使用：

```python
import pickle
import cv2
import os

# 读取 PKL
with open('output/rp_seq_3rd_bbox.pkl', 'rb') as f:
    bbox_data = pickle.load(f)

img_root = './images/rp_seq_3rd'

for rel_path, data in bbox_data.items():
    if data is None:
        continue  # 未检测到人
        
    bbox = data['bbox'] # [x, y, w, h]
    x, y, w, h = map(int, bbox)
    
    # 读取图片
    img_path = os.path.join(img_root, rel_path)
    img = cv2.imread(img_path)
    
    if img is None: continue
    
    # 裁剪
    crop = img[y:y+h, x:x+w]
    
    # 保存或处理 crop...
```
