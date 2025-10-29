# 🎯 Dual-View V2 快速参考

## 修改完成 ✅

### 1. SMPLX FK一致性 (3个修复)
- ✅ Mo2Cap2映射: [0,1,2,...] → [12,17,19,21,16,18,20,2,5,8,11,1,4,7,10]
- ✅ 骨盆局部化: `joints = joints - joints[:, 0:1, :]`
- ✅ 手部姿态支持: `forward(body_pose, global_orient, betas, left_hand_pose, right_hand_pose)`

### 2. TensorBoard日志 (自动)
- ✅ 训练loss: 每50次迭代自动记录 (`train/*`)
- ✅ 验证loss: 每1个epoch通过EvalLossHook记录 (`val/*`)
- ✅ 7个loss全部记录

### 3. 验证loss计算 (新hook)
- ✅ `mmpose/core/evaluation/eval_loss_hook.py`
- ✅ Config启用: `compute_loss=True`

## 测试

```bash
# 验证所有功能
python test_dual_view_v2_complete.py

# 预期输出:
✅ Config: compute_loss=True, TensorBoard=True
✅ EvalLossHook imported
✅ SMPLX FK: hand poses supported
✅ Joint extraction: correct mapping + localization
```

## 训练

```bash
# 单GPU
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_train.py

# TensorBoard (另一个终端)
tensorboard --logdir=./work_dirs/bedlam_dual_view_train --port=6006
```

## 监控

### TensorBoard (http://localhost:6006)
**训练 (每50次迭代):**
- `train/root_pose_loss`
- `train/body_pose_loss`
- `train/shape_loss`
- `train/left_hand_pose_loss`
- `train/right_hand_pose_loss`
- `train/mpjpe_loss_mo2cap2`
- `train/mpjpe_loss_wholebody`

**验证 (每1个epoch):**
- `val/root_pose_loss`
- `val/body_pose_loss`
- `val/shape_loss`
- `val/left_hand_pose_loss`
- `val/right_hand_pose_loss`
- `val/mpjpe_loss_mo2cap2`
- `val/mpjpe_loss_wholebody`
- `val/MPJPE`
- `val/PA-MPJPE`

## 文档

- **中文总结**: `DUAL_VIEW_V2_COMPLETE_SUMMARY_CN.md`
- **技术详情**: `DUAL_VIEW_V2_FK_AND_LOGGING_COMPLETE.md`
- **测试脚本**: `test_dual_view_v2_complete.py`
- **本参考**: `DUAL_VIEW_V2_QUICK_REFERENCE.md`

## 系统架构

```
POV+Third → ViT → 21 tokens → 4 heads → SMPLX FK → 7 losses → TensorBoard
                     ↓            ↓         ↓          ↓
                  1+18+1+1    独立回归   手部姿态   train+val
```

## 全部完成！🎉
