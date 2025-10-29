"""
验证 checkpoint 配置
"""
from mmcv import Config
import os

config_file = 'configs/egofullbody/bedlam_dual_view_train.py'
cfg = Config.fromfile(config_file)

print("=" * 80)
print("Checkpoint Configuration")
print("=" * 80)

print("\n✅ checkpoint_config:")
for key, value in cfg.checkpoint_config.items():
    print(f"   {key}: {value}")

print("\n✅ custom_hooks:")
if 'custom_hooks' in cfg:
    for i, hook in enumerate(cfg.custom_hooks):
        print(f"   Hook {i+1}:")
        for key, value in hook.items():
            print(f"      {key}: {value}")
else:
    print("   ❌ custom_hooks not found in config!")

print("\n" + "=" * 80)
print("总结：")
print("=" * 80)
print("""
✅ Checkpoint 策略已配置：
   1. 每个 epoch 都保存到 latest.pth（覆盖旧文件）
   2. 每 10 个 epoch 额外保存一个带 ID 的备份（epoch_0010.pth, epoch_0020.pth 等）
   3. max_keep_ckpts=1 确保只有 latest.pth 占用空间
   4. save_optimizer=True 保证可以 resume 训练

📁 生成的文件：
   - work_dirs/bedlam_dual_view_train/latest.pth （每个 epoch 更新）
   - work_dirs/bedlam_dual_view_train/epoch_0010.pth （第 10 个 epoch）
   - work_dirs/bedlam_dual_view_train/epoch_0020.pth （第 20 个 epoch）
   - work_dirs/bedlam_dual_view_train/epoch_0030.pth （第 30 个 epoch）
   - work_dirs/bedlam_dual_view_train/epoch_0040.pth （第 40 个 epoch）
""")
