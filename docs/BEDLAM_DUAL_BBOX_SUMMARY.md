# BEDLAM双视角Bbox预处理 - 快速总结

## 📋 新增内容

在原有的BEDLAM双视角预处理基础上，添加了**bbox预计算功能**：

### 1. 新脚本
- ✅ `preprocess_bedlam_dual_with_bbox.py` - 主预处理脚本（含bbox）
- ✅ `verify_bedlam_dual_with_bbox_pkl.py` - 增强验证脚本
- ✅ `run_bedlam_dual_bbox_preprocessing.sh` - 快速启动脚本

### 2. 新功能
- ✅ 使用MMDetection Faster R-CNN检测3rd view图片中的人物
- ✅ 应用SMPLer-X的bbox处理流程（sanitize + aspect ratio + padding）
- ✅ bbox质量评估和统计
- ✅ 检测失败时自动使用整图作为fallback
- ✅ 可选的bbox可视化

### 3. PKL输出格式变化

**原格式**：
```python
{
    'pov_img_path': str,
    '3rd_img_path': str,
    'mo2cap2_local_joints': (15, 3),
    'renderpeople_local_joints': (55, 3),
    'smplx_params': {...}
}
```

**新格式（新增3个字段）**：
```python
{
    'pov_img_path': str,
    '3rd_img_path': str,
    'bbox_3rd': [x, y, w, h],              # ⭐ 新增：处理后的bbox
    'bbox_3rd_raw': [x1, y1, x2, y2, score], # ⭐ 新增：原始检测结果
    'bbox_quality': float,                  # ⭐ 新增：质量分数 (0-1)
    'mo2cap2_local_joints': (15, 3),
    'renderpeople_local_joints': (55, 3),
    'smplx_params': {...}
}
```

## 🚀 快速开始（3步）

### Step 1: 下载检测器权重
```bash
mkdir -p pretrained_models/mmdet
cd pretrained_models/mmdet
wget https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
cd ../..
```

### Step 2: 运行预处理
```bash
conda activate VR_egowholemocap
bash scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh
```

### Step 3: 验证结果
脚本会自动验证，也可以手动运行：
```bash
python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
    --pkl_file data/bedlam_dual/train_with_bbox.pkl \
    --img_pov_dir /path/to/pov \
    --img_3rd_dir /path/to/3rd \
    --visualize
```

## 📊 核心实现

### Bbox处理流程（基于SMPLer-X）

```python
# 1. 检测人物
bbox_raw = detect_person_bbox(detector, img_path, conf_thr=0.5)
# → [x1, y1, x2, y2, score]

# 2. 转换格式
bbox_xywh = xyxy_to_xywh(bbox_raw)
# → [x, y, w, h]

# 3. SMPLer-X处理
bbox_processed = process_bbox(bbox_xywh, img_w, img_h, ratio=1.25)
# → 边界检查 + 宽高比(192/256) + 扩展1.25倍
```

### 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `conf_thr` | 0.5 | 检测置信度阈值 |
| `bbox_ratio` | 1.25 | bbox扩展比例 |
| `aspect_ratio` | 0.75 | 宽高比 (192/256) |

## 📁 文件说明

```
scripts/dataset_preprocess/
├── preprocess_bedlam_dual_data.py              # 原始版本（无bbox）
├── preprocess_bedlam_dual_with_bbox.py         # ⭐ 新版本（含bbox）
├── verify_bedlam_dual_pkl.py                   # 原始验证
├── verify_bedlam_dual_with_bbox_pkl.py         # ⭐ 新验证（含bbox）
└── run_bedlam_dual_bbox_preprocessing.sh       # ⭐ 快速启动脚本

docs/
└── BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md     # ⭐ 完整使用指南
```

## 🔍 验证输出示例

```
📊 Bbox质量统计:
   平均质量: 0.847
   最小质量: 0.352
   最大质量: 0.985
   中位数: 0.876
   
   高质量 (≥0.8): 1850 (85.3%)
   中等质量 (0.5-0.8): 280 (12.9%)
   低质量 (<0.5): 39 (1.8%)
   
   检测失败(使用整图): 12 (0.6%)
```

## 🎯 与训练集成

在你的Dataset类中使用预计算的bbox：

```python
class BEDLAMDualDataset:
    def __getitem__(self, idx):
        data = self.data_list[idx]
        
        # 加载3rd view图片
        img_3rd = load_img(data['3rd_img_path'])
        
        # 使用预计算的bbox
        bbox = data['bbox_3rd']  # [x, y, w, h]
        
        # Crop图片
        img_cropped = crop_image(img_3rd, bbox)
        
        # ... 后续处理
```

## 📚 参考文档

- **完整指南**: `docs/BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md`
- **SMPLer-X Bbox文档**: `BBOX_PROCESSING_DOCUMENTATION.md`
- **快速参考**: `BBOX_QUICK_REFERENCE.md`

## ⚙️ 自定义配置

在快速启动脚本中修改配置：

```bash
# 编辑 scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh

# 数据路径
POV_IMG_DIR="/your/path/to/pov"
THIRD_IMG_DIR="/your/path/to/3rd"

# Bbox参数
CONF_THR=0.5       # 置信度阈值（降低以包含更多检测）
BBOX_RATIO=1.25    # 扩展比例（增大以包含更多身体部分）

# 可视化
VISUALIZE=true     # 生成bbox可视化
```

## 🐛 故障排除

| 问题 | 解决方案 |
|------|---------|
| 检测器权重找不到 | 运行脚本会自动下载，或手动下载到`pretrained_models/mmdet/` |
| 检测失败率高 | 降低`conf_thr`到0.3，或使用更强的检测器 |
| Bbox质量低 | 调整`bbox_ratio`，或使用可视化检查实际情况 |
| 处理速度慢 | 确保使用GPU，或换用YOLOX检测器 |

## ✅ 完成检查清单

- [ ] 下载检测器权重
- [ ] 确认数据路径正确
- [ ] 激活conda环境
- [ ] 运行预处理脚本
- [ ] 验证PKL文件
- [ ] 检查bbox可视化
- [ ] 更新训练配置以使用新PKL

---

**最后更新**: 2025-10-21  
**版本**: 1.0
