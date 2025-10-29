# BEDLAM双视角Bbox预处理 - 文件索引

## 📦 新增文件清单

### 1. 主要脚本

#### `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py`
**功能**: BEDLAM双视角数据预处理主脚本（含bbox预计算）

**特性**:
- ✅ 使用MMDetection Faster R-CNN检测3rd view图片中的人物
- ✅ 应用SMPLer-X风格的bbox处理（sanitize + aspect ratio + padding）
- ✅ 自动评估bbox质量
- ✅ 检测失败时使用整图作为fallback
- ✅ 可选的bbox可视化（前100张）

**用法**:
```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir /path/to/pov \
    --third_img_dir /path/to/3rd \
    --smplx_dir /path/to/npz \
    --smplx_model_dir /path/to/smplx \
    --output_pkl data/bedlam_dual/train_with_bbox.pkl \
    --visualize
```

---

#### `scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py`
**功能**: 验证生成的PKL文件完整性和bbox质量

**检查项**:
- ✅ 文件加载正常
- ✅ 数据格式正确
- ✅ Bbox数据有效
- ✅ SMPLX参数维度
- ✅ 图片路径存在
- ✅ Bbox质量统计
- ✅ 可选bbox可视化

**用法**:
```bash
python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
    --pkl_file data/bedlam_dual/train_with_bbox.pkl \
    --img_pov_dir /path/to/pov \
    --img_3rd_dir /path/to/3rd \
    --visualize
```

---

#### `scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh`
**功能**: 一键运行完整预处理流程的bash脚本

**特性**:
- ✅ 自动检查数据目录
- ✅ 自动下载检测器权重（如果缺失）
- ✅ 运行预处理
- ✅ 自动验证PKL文件
- ✅ 生成可视化结果

**用法**:
```bash
conda activate VR_egowholemocap
bash scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh
```

---

### 2. 文档

#### `docs/BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md`
**功能**: 完整的使用指南（7000+字）

**内容**:
- 📋 概述和新增功能
- 📦 输出PKL格式说明
- 🚀 详细使用方法
- 📊 Bbox质量评估标准
- 🎨 可视化说明
- 🔧 自定义检测器配置
- 🚨 常见问题解答
- 📁 完整工作流程
- 🔬 技术细节

**阅读对象**: 首次使用或需要详细了解的用户

---

#### `docs/BEDLAM_DUAL_BBOX_SUMMARY.md`
**功能**: 快速总结（精简版）

**内容**:
- 📋 新增内容概述
- 🚀 快速开始（3步）
- 📊 核心实现
- 🔍 验证输出示例
- 🎯 训练集成方法
- 🐛 故障排除

**阅读对象**: 熟悉预处理流程，只需快速参考的用户

---

### 3. 参考文档（来自SMPLer-X）

#### `BBOX_PROCESSING_DOCUMENTATION.md`
**功能**: SMPLer-X的bbox处理完整文档

**内容**:
- Bbox获取方式（训练 vs 推理）
- 核心函数详解
- 完整Pipeline流程
- 无GT bbox场景的迁移方案
- 迁移到MMPose的建议

**用途**: 理解bbox处理的理论基础和SMPLer-X原始实现

---

#### `BBOX_QUICK_REFERENCE.md`
**功能**: SMPLer-X bbox处理快速参考卡片

**内容**:
- 快速开始3步走
- 核心bbox处理逻辑
- 关键参数配置
- 常见问题速查

**用途**: 快速查找bbox处理相关参数和代码片段

---

## 📊 文件关系图

```
参考文档 (SMPLer-X)
├── BBOX_PROCESSING_DOCUMENTATION.md  ← 理论基础
└── BBOX_QUICK_REFERENCE.md           ← 快速参考
         ↓
    实现脚本 (BEDLAM)
    ├── preprocess_bedlam_dual_with_bbox.py     ← 主脚本
    ├── verify_bedlam_dual_with_bbox_pkl.py     ← 验证脚本
    └── run_bedlam_dual_bbox_preprocessing.sh   ← 启动脚本
         ↓
    使用文档 (BEDLAM)
    ├── BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md ← 完整指南
    └── BEDLAM_DUAL_BBOX_SUMMARY.md             ← 快速总结
```

## 🚀 推荐使用流程

### 第一次使用（详细流程）

1. **阅读概述**: `docs/BEDLAM_DUAL_BBOX_SUMMARY.md`
2. **查看完整指南**: `docs/BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md`
3. **（可选）了解原理**: `BBOX_PROCESSING_DOCUMENTATION.md`
4. **运行预处理**: `bash scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh`
5. **检查结果**: 查看可视化输出

### 后续使用（快速流程）

1. **快速参考**: `docs/BEDLAM_DUAL_BBOX_SUMMARY.md`
2. **直接运行**: `bash scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh`
3. **参数调整**: 编辑启动脚本中的配置

### 遇到问题

1. **常见问题**: `docs/BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md` → 常见问题章节
2. **参数查询**: `BBOX_QUICK_REFERENCE.md`
3. **深入理解**: `BBOX_PROCESSING_DOCUMENTATION.md`

## 📝 快速命令参考

### 预处理数据
```bash
# 使用快速启动脚本（推荐）
bash scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh

# 或手动运行
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir /path/to/pov \
    --third_img_dir /path/to/3rd \
    --smplx_dir /path/to/npz \
    --smplx_model_dir /path/to/smplx \
    --output_pkl data/bedlam_dual/train_with_bbox.pkl \
    --conf_thr 0.5 \
    --bbox_ratio 1.25 \
    --visualize
```

### 验证PKL
```bash
python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
    --pkl_file data/bedlam_dual/train_with_bbox.pkl \
    --img_pov_dir /path/to/pov \
    --img_3rd_dir /path/to/3rd \
    --visualize
```

### 下载检测器权重
```bash
mkdir -p pretrained_models/mmdet
cd pretrained_models/mmdet
wget https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
cd ../..
```

## 🔧 自定义配置

### 编辑快速启动脚本
```bash
vim scripts/dataset_preprocess/run_bedlam_dual_bbox_preprocessing.sh

# 主要配置项:
POV_IMG_DIR="/your/path"
THIRD_IMG_DIR="/your/path"
CONF_THR=0.5           # 检测置信度
BBOX_RATIO=1.25        # bbox扩展比例
VISUALIZE=true         # 是否可视化
```

### 或直接修改Python参数
```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --conf_thr 0.3 \        # 降低置信度阈值
    --bbox_ratio 1.5 \      # 增大扩展比例
    --cpu                   # 使用CPU而非GPU
```

## 📊 输出文件说明

### 预处理输出
- `data/bedlam_dual/train_with_bbox.pkl` - 包含bbox的训练数据
- `bbox_visualizations/` - bbox检测可视化（可选）

### 验证输出
- `bbox_verify_vis/` - 验证过程的可视化（可选）
- 终端输出包含详细的统计信息

## ✅ 完成检查清单

使用前：
- [ ] 阅读 `BEDLAM_DUAL_BBOX_SUMMARY.md`
- [ ] 准备好数据路径
- [ ] 下载检测器权重
- [ ] 激活conda环境

运行中：
- [ ] 执行预处理脚本
- [ ] 观察处理进度和统计信息
- [ ] 检查是否有大量检测失败

运行后：
- [ ] 验证PKL文件
- [ ] 查看bbox可视化结果
- [ ] 检查bbox质量统计
- [ ] 更新训练配置使用新PKL

## 🆘 获取帮助

| 需求 | 查看文档 |
|------|---------|
| 快速开始 | `BEDLAM_DUAL_BBOX_SUMMARY.md` |
| 详细指南 | `BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md` |
| 参数含义 | `BBOX_QUICK_REFERENCE.md` |
| 原理理解 | `BBOX_PROCESSING_DOCUMENTATION.md` |
| 故障排除 | `BEDLAM_DUAL_BBOX_PREPROCESSING_GUIDE.md` → 常见问题 |

---

**创建日期**: 2025-10-21  
**版本**: 1.0  
**作者**: Boyang (基于SMPLer-X bbox处理流程)
