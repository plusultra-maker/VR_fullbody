# 🚀 BEDLAM Dual-View 训练快速启动

**日期**: 2025-10-20  
**状态**: ✅ 准备就绪

---

## ⚡ 一键启动

```bash
# 确保在正确的环境和目录
conda activate VR_egowholemocap
cd /home/boyang_intern/VR_fullbody

# 启动训练（推荐）
bash scripts/run_bedlam_dual_training.sh
```

---

## 📋 启动前检查清单

### 自动检查（脚本会自动完成）
- ✅ 配置文件存在
- ✅ 训练数据存在 (train.pkl)
- ✅ POV图片目录存在
- ✅ 3rd图片目录存在
- ✅ GPU可用性检查

### 手动检查（可选）
```bash
# 1. 检查数据完整性
ls -lh data/bedlam_dual/annotations/*.pkl
# 期望看到: train.pkl (44.48 MB), val.pkl (5.56 MB), test.pkl (5.56 MB)

# 2. 检查GPU
nvidia-smi
# 确保有足够的可用显存 (每块GPU至少12GB)

# 3. 检查conda环境
conda info | grep "active environment"
# 应该显示: VR_egowholemocap
```

---

## 🎮 训练命令

### 方式1: 启动脚本（最简单，推荐）
```bash
bash scripts/run_bedlam_dual_training.sh
```
- 自动检查所有依赖
- 显示详细配置信息
- 需要用户确认后启动
- 支持自动调整GPU数量

### 方式2: 分布式训练（4 GPUs）
```bash
bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4
```

### 方式3: 指定GPU
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_train.sh \
    configs/egofullbody/bedlam_dual_view_train.py 4
```

### 方式4: 单GPU（仅调试）
```bash
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py
```

---

## 📊 训练配置概览

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
           BEDLAM Dual-View 训练配置
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
模型:           DualViewPose (~194M params)
数据集:         31,291 dual-view pairs
  - 训练集:     25,032 (80%)
  - 验证集:      3,129 (10%)
  - 测试集:      3,130 (10%)

训练参数:
  - Epochs:      60
  - Batch Size:  16 per GPU
  - Learning Rate: 1e-4
  - Optimizer:   Adam
  - GPUs:        4 (推荐)

预计训练时间:
  - 4× V100:     3-4 天
  - 4× RTX 3090: 2-3 天
  - 单GPU:       12-15 天

显存需求:
  - ~12-16 GB per GPU (batch_size=16)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## 📈 监控训练

### WandB实时监控（推荐）
```
项目名称: bedlam_dual_view
实验名称: bedlam_dual_vit_smplx
网址: https://wandb.ai/your-user/bedlam_dual_view
```

**监控指标**:
- Total Loss (总损失)
- Body Pose Loss (身体姿态)
- Betas Loss (形状参数)
- Global Orient Loss (全局旋转)
- Transl Loss (位移)
- Hand Pose Loss (手部)
- MPJPE (验证集，每5个epoch)
- Learning Rate

### 本地日志
```bash
# 实时查看训练日志
tail -f work_dirs/bedlam_dual_view_train/*.log

# 查看最近的checkpoints
ls -lht work_dirs/bedlam_dual_view_train/*.pth | head
```

---

## 💾 输出文件

### 训练过程文件
```
work_dirs/bedlam_dual_view_train/
├── *.log                    # 训练日志
├── epoch_*.pth              # 每5个epoch的checkpoint
├── latest.pth               # 最新checkpoint
├── best_mpjpe.pth           # 最佳MPJPE模型
└── *.json                   # 评估结果
```

### 重要文件
- **best_mpjpe.pth**: 验证集上MPJPE最低的模型（用于测试）
- **latest.pth**: 最新的checkpoint（用于恢复训练）
- ***.log**: 包含所有训练信息的日志文件

---

## 🔥 训练中常见操作

### 查看训练进度
```bash
# 实时日志
tail -f work_dirs/bedlam_dual_view_train/*.log

# 查看最后100行
tail -n 100 work_dirs/bedlam_dual_view_train/*.log

# 搜索特定内容
grep "Epoch" work_dirs/bedlam_dual_view_train/*.log | tail -n 20
```

### 暂停训练
```bash
# 按 Ctrl+C
# 会自动保存当前checkpoint为latest.pth
```

### 恢复训练
```bash
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
    --resume-from work_dirs/bedlam_dual_view_train/latest.pth
```

### 查看GPU使用情况
```bash
# 实时监控
watch -n 1 nvidia-smi

# 查看GPU利用率
nvidia-smi dmon -s u
```

---

## 🐛 常见问题速查

| 问题 | 快速解决 |
|-----|---------|
| **OOM (显存不足)** | 编辑配置文件: `samples_per_gpu=16` → `8` |
| **Loss是NaN** | 降低学习率: `lr=1e-4` → `lr=1e-5` |
| **数据加载慢** | 增加workers: `workers_per_gpu=4` → `8` |
| **GPU利用率低** | 检查workers数量，确保数据加载不是瓶颈 |
| **训练速度慢** | 检查GPU型号，V100/A100速度正常 |
| **找不到模块** | 确保conda环境正确: `conda activate VR_egowholemocap` |

---

## ✅ 训练完成后

### 1. 评估模型
```bash
python tools/test.py \
    configs/egofullbody/bedlam_dual_view_train.py \
    work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
    --eval mpjpe
```

### 2. 可视化预测（待实现）
```bash
python demo/demo_whole_body_diffusion.py \
    --config configs/egofullbody/bedlam_dual_view_train.py \
    --checkpoint work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
    --pov-img data/demo/pov_sample.jpg \
    --third-img data/demo/third_sample.jpg
```

### 3. 分析结果
```bash
# 查看验证集最佳MPJPE
grep "best_mpjpe" work_dirs/bedlam_dual_view_train/*.log

# 查看训练曲线（WandB Dashboard）
# https://wandb.ai/your-user/bedlam_dual_view
```

---

## 📚 更多文档

- **详细实现**: `docs/BEDLAM_DUAL_COMPLETION_REPORT.md`
- **模型架构**: `docs/BEDLAM_DUAL_MODEL_SUMMARY.md`
- **测试结果**: `docs/BEDLAM_DUAL_TESTING_RESULTS.md`
- **完整指南**: `docs/BEDLAM_DUAL_QUICKSTART_TRAINING.md`
- **进度记录**: `docs/BEDLAM_DUAL_IMPLEMENTATION_PROGRESS.md`

---

## 🎉 开始训练！

```bash
# 一键启动
bash scripts/run_bedlam_dual_training.sh
```

祝训练顺利！如有问题，请查看上述文档或检查日志。🚀

---

**最后更新**: 2025-10-20  
**准备状态**: 🟢 就绪
