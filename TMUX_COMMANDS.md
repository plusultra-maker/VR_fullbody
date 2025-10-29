# BEDLAM训练 - Tmux使用指南

## 📺 查看训练进度

### 方法1: 附加到tmux会话（推荐）
```bash
tmux attach -t bedlam_training
```
**提示**: 
- 按 `Ctrl+B` 然后按 `D` 可以分离（detach）会话而不停止训练
- 会话会一直运行直到训练完成或你手动停止

### 方法2: 查看tmux输出（不进入会话）
```bash
tmux capture-pane -t bedlam_training -p | tail -50
```

---

## 🎮 Tmux常用命令

### 查看所有会话
```bash
tmux list-sessions
# 或简写
tmux ls
```

### 附加到会话
```bash
tmux attach -t bedlam_training
# 或简写
tmux a -t bedlam_training
```

### 分离会话（在tmux内部）
按键: `Ctrl+B` 然后按 `D`

### 停止训练并删除会话
```bash
tmux kill-session -t bedlam_training
```

### 在tmux内滚动查看历史输出
1. 按 `Ctrl+B` 然后按 `[` 进入滚动模式
2. 使用↑↓或PageUp/PageDown滚动
3. 按 `q` 退出滚动模式

---

## 🔍 监控训练状态

### 检查GPU使用情况
```bash
watch -n 1 nvidia-smi
```

### 查看训练日志文件
```bash
# 实时查看
tail -f work_dirs/my_bedlam_ego_fisheye_vit/*.log

# 查看最后100行
tail -100 work_dirs/my_bedlam_ego_fisheye_vit/*.log
```

### 检查checkpoint
```bash
ls -lh work_dirs/my_bedlam_ego_fisheye_vit/*.pth
```

---

## ⚠️ 故障排除

### 如果tmux会话不存在
```bash
# 重新创建会话
tmux new-session -d -s bedlam_training
tmux send-keys -t bedlam_training "cd /home/boyang_intern/VR_fullbody" C-m
tmux send-keys -t bedlam_training "conda activate VR_egowholemocap" C-m
tmux send-keys -t bedlam_training "CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/my_bedlam_ego_train.py" C-m
```

### 如果训练意外停止
```bash
# 检查最后的错误
tmux capture-pane -t bedlam_training -p | tail -100

# 或查看日志
tail -100 work_dirs/my_bedlam_ego_fisheye_vit/*.log
```

---

## 🎯 当前训练配置

- **会话名称**: `bedlam_training`
- **GPU**: GPU:1 (CUDA_VISIBLE_DEVICES=1)
- **配置文件**: `configs/egofullbody/my_bedlam_ego_train.py`
- **工作目录**: `work_dirs/my_bedlam_ego_fisheye_vit`
- **训练集**: 25,032 样本
- **验证集**: 200 样本（测试模式）
- **Batch Size**: 32
- **Epochs**: 10
- **开始时间**: 2025-10-17 01:56

---

## 🚀 快速命令参考

| 操作 | 命令 |
|------|------|
| 查看训练 | `tmux attach -t bedlam_training` |
| 分离会话 | `Ctrl+B` → `D` |
| 查看GPU | `nvidia-smi` |
| 列出会话 | `tmux ls` |
| 停止训练 | `tmux kill-session -t bedlam_training` |
| 查看日志 | `tail -f work_dirs/my_bedlam_ego_fisheye_vit/*.log` |
