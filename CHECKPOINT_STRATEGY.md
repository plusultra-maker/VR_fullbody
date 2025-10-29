# Checkpoint 保存策略文档

## 概述

修改了 `bedlam_dual_view_train.py` 配置文件，实现了新的 checkpoint 保存策略：

1. **每个 epoch 都保存到 `latest.pth`**（覆盖旧文件，节省空间）
2. **每 10 个 epoch 保存一个带 ID 的备份**（`epoch_0010.pth`, `epoch_0020.pth` 等）用于后续单独测试

## 实现细节

### 1. 配置文件修改

**文件**：`configs/egofullbody/bedlam_dual_view_train.py`

#### Checkpoint 配置
```python
checkpoint_config = dict(
    interval=1,              # 每 1 epoch 保存一次
    max_keep_ckpts=1,        # 只保留 latest.pth，节省空间
    save_last=True,          # 总是保存为 latest.pth
    save_optimizer=True,     # 保存优化器状态用于 resume
    create_symlink=True,     # 创建软链方便使用
)
```

#### 自定义 Hooks 配置
```python
custom_hooks = [
    dict(
        type='DualViewCheckpointHook',
        backup_interval=10,  # 每 10 个 epoch 保存一个备份
    )
]
```

### 2. 自定义 Hook 实现

**文件**：`mmpose/core/checkpoint_hook.py`

创建了 `DualViewCheckpointHook` 类，继承自 mmcv 的 `CheckpointHook`：
- 每个 epoch 调用父类方法保存到 `latest.pth`
- 每 `backup_interval` 个 epoch，从 `latest.pth` 复制到 `epoch_XXXX.pth`

```python
@HOOKS.register_module(name='DualViewCheckpointHook')
class DualViewCheckpointHook(CheckpointHook):
    def after_train_epoch(self, runner):
        # 调用父类保存 latest.pth
        super().after_train_epoch(runner)
        
        # 每 10 个 epoch 保存备份
        if self.backup_interval > 0 and (runner.epoch + 1) % self.backup_interval == 0:
            backup_filename = f'epoch_{runner.epoch + 1:04d}.pth'
            # ... 复制逻辑
```

### 3. 注册和导入

**文件**：`mmpose/__init__.py`

- 在 checkpoint_hook.py 中使用 `@HOOKS.register_module()` 注册
- 在 mmpose/__init__.py 中导入并导出

## 生成的文件结构

训练后，`work_dirs/bedlam_dual_view_train/` 目录中会生成：

```
work_dirs/bedlam_dual_view_train/
├── latest.pth              # 最新的 checkpoint（每个 epoch 更新）
├── epoch_0010.pth          # 第 10 个 epoch 的备份
├── epoch_0020.pth          # 第 20 个 epoch 的备份
├── epoch_0030.pth          # 第 30 个 epoch 的备份
├── epoch_0040.pth          # 第 40 个 epoch 的备份（最后）
├── 20251024_031904/        # TensorBoard logs
├── *.log                   # 训练日志
└── ...
```

## 使用场景

### 继续训练
```bash
python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
    --resume-from work_dirs/bedlam_dual_view_train/latest.pth
```

### 测试特定 epoch
```bash
# 测试第 10 个 epoch
python tools/test.py configs/egofullbody/bedlam_dual_view_train.py \
    work_dirs/bedlam_dual_view_train/epoch_0010.pth --eval mpjpe

# 测试第 20 个 epoch
python tools/test.py configs/egofullbody/bedlam_dual_view_train.py \
    work_dirs/bedlam_dual_view_train/epoch_0020.pth --eval mpjpe

# 测试最后的 checkpoint
python tools/test.py configs/egofullbody/bedlam_dual_view_train.py \
    work_dirs/bedlam_dual_view_train/latest.pth --eval mpjpe
```

## 优势

✅ **节省空间**
- 只保留 `latest.pth`，其他 checkpoint 被覆盖
- 对于 194M 参数的大模型，每个 checkpoint ~600MB，可节省大量存储

✅ **方便恢复**
- `latest.pth` 包含完整的优化器状态，可随时恢复训练
- 如果训练意外中断，可从 `latest.pth` 恢复

✅ **便于对比**
- 每 10 个 epoch 保存一个备份，便于分析训练进度
- 可以对比不同 epoch 的模型性能

✅ **灵活性强**
- 可以通过修改 `backup_interval` 改变备份频率
- 配置参数化，易于定制

## 修改项目

为了实现这个功能，修改了以下文件：

1. ✅ `configs/egofullbody/bedlam_dual_view_train.py`
   - 修改 `checkpoint_config`
   - 添加 `custom_hooks`

2. ✅ `mmpose/core/checkpoint_hook.py`
   - 创建新文件（自定义 checkpoint hook）

3. ✅ `mmpose/__init__.py`
   - 导入 DualViewCheckpointHook

## 测试

已通过测试脚本 `test_checkpoint_config.py` 验证：
- ✅ checkpoint_config 配置正确
- ✅ custom_hooks 配置正确
- ✅ DualViewCheckpointHook 可正确导入并注册

---

**特点总结**：

| 功能 | 实现方式 |
|------|--------|
| 每个 epoch 保存 latest.pth | mmcv 原生支持（save_last=True） |
| 只保留最新 checkpoint | max_keep_ckpts=1 |
| 节省空间 | 覆盖旧 checkpoint |
| 每 10 epoch 保存备份 | 自定义 DualViewCheckpointHook |
| 支持 resume | save_optimizer=True |

