"""
Custom checkpoint hook for dual-view training

功能：
1. 每个 epoch 都保存到 latest.pth（覆盖，节省空间）
2. 每 N 个 epoch 额外保存一个带 epoch 号的备份（epoch_0010.pth, epoch_0020.pth 等）
"""

import os
import shutil
from mmcv.runner import CheckpointHook
from mmcv.runner.hooks import HOOKS


@HOOKS.register_module(name='DualViewCheckpointHook')
class DualViewCheckpointHook(CheckpointHook):
    """
    自定义 checkpoint hook
    
    参数：
        interval (int): 保存间隔（默认每个 epoch）
        save_last (bool): 是否总是保存为 latest.pth
        save_optimizer (bool): 是否保存优化器状态
        backup_interval (int): 备份间隔，每 N 个 epoch 保存一个带 ID 的备份（默认 10）
    
    行为：
        - 每个 epoch：保存到 latest.pth（覆盖旧文件）
        - 每 backup_interval 个 epoch：额外保存到 epoch_XXXX.pth
    """
    
    def __init__(self, backup_interval=10, **kwargs):
        self.backup_interval = backup_interval
        super().__init__(**kwargs)
    
    def after_train_epoch(self, runner):
        """在每个训练 epoch 后调用"""
        # 调用父类方法保存 checkpoint
        super().after_train_epoch(runner)
        
        # 额外的备份逻辑
        if self.backup_interval > 0 and (runner.epoch + 1) % self.backup_interval == 0:
            # 保存备份 checkpoint
            backup_filename = f'epoch_{runner.epoch + 1:04d}.pth'
            filepath = os.path.join(runner.work_dir, backup_filename)
            
            # 从 latest.pth 复制
            latest_path = os.path.join(runner.work_dir, 'latest.pth')
            if os.path.exists(latest_path):
                shutil.copy(latest_path, filepath)
                runner.logger.info(f'Saved backup checkpoint to {backup_filename}')
