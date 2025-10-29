# Copyright (c) OpenMMLab. All rights reserved.
"""
Validation Loss Hook for Dual-View Pose Estimation

This hook computes all training losses on the validation set and logs them to:
1. TensorBoard (val/loss_name format)
2. Text logs

Usage in config:
    evaluation = dict(
        interval=1,
        metric='mpjpe',
        save_best='MPJPE',
        rule='less',
        compute_loss=True,  # Enable loss computation
    )
"""

import torch
from mmcv.runner import Hook
from mmcv.parallel import is_module_wrapper


class EvalLossHook(Hook):
    """
    Hook to compute validation losses during evaluation.
    
    This hook runs after evaluation and computes all training losses
    on the validation set, then logs them to TensorBoard and text logs.
    
    Args:
        dataloader: Validation dataloader
        interval (int): Evaluation interval (epochs)
        by_epoch (bool): Whether to evaluate by epoch
    """
    
    def __init__(self, dataloader, interval=1, by_epoch=True):
        self.dataloader = dataloader
        self.interval = interval
        self.by_epoch = by_epoch
    
    def _should_evaluate(self, runner):
        """Check if evaluation should run at this iteration/epoch."""
        if not self.by_epoch:
            return runner.iter % self.interval == 0 if self.interval > 0 else False
        else:
            return (runner.epoch + 1) % self.interval == 0 if self.interval > 0 else False
    
    def after_train_epoch(self, runner):
        """Compute validation losses after each training epoch."""
        if not self.by_epoch or not self._should_evaluate(runner):
            return
        
        self._compute_and_log_losses(runner)
    
    def after_train_iter(self, runner):
        """Compute validation losses after training iterations."""
        if self.by_epoch or not self._should_evaluate(runner):
            return
        
        self._compute_and_log_losses(runner)
    
    def _compute_and_log_losses(self, runner):
        """
        Compute all losses on validation set and log to TensorBoard.
        
        This function:
        1. Sets model to eval mode
        2. Iterates through validation set
        3. Computes all losses (return_loss=True)
        4. Averages losses across all batches
        5. Logs to TensorBoard with 'val/' prefix
        """
        runner.logger.info('Computing validation losses...')
        
        # Get model (unwrap if wrapped by DataParallel)
        model = runner.model
        if is_module_wrapper(model):
            model = model.module
        
        # Set to eval mode
        model.eval()
        
        # Accumulate losses across batches
        loss_accum = {}
        num_batches = 0
        
        with torch.no_grad():
            for data_batch in self.dataloader:
                # Move data to GPU
                for key, value in data_batch.items():
                    if isinstance(value, torch.Tensor):
                        data_batch[key] = value.cuda()
                
                # Extract data for forward pass
                pov_img = data_batch['pov_img']
                third_img = data_batch['third_img']
                
                # Reconstruct smplx_params dict from flattened keys
                target = {}
                for key in list(data_batch.keys()):
                    if key.startswith('smplx_'):
                        param_name = key.replace('smplx_', '')
                        target[param_name] = data_batch[key]
                
                target_weight = data_batch.get('smplx_params_weight', None)
                img_metas = data_batch.get('img_metas', None)
                
                # Forward pass with loss computation
                losses = model(
                    pov_img, third_img,
                    target=target,
                    target_weight=target_weight,
                    img_metas=img_metas,
                    return_loss=True
                )
                
                # Accumulate each loss
                for loss_name, loss_value in losses.items():
                    if isinstance(loss_value, torch.Tensor):
                        loss_value = loss_value.item()
                    
                    if loss_name not in loss_accum:
                        loss_accum[loss_name] = 0.0
                    loss_accum[loss_name] += loss_value
                
                num_batches += 1
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in loss_accum.items()}
        
        # Log to TensorBoard
        for loss_name, loss_value in avg_losses.items():
            runner.log_buffer.output[f'val/{loss_name}'] = loss_value
        
        # Log to text
        loss_str = ', '.join([f'{k}: {v:.4f}' for k, v in avg_losses.items()])
        runner.logger.info(f'Validation losses - {loss_str}')
        
        # Back to train mode
        model.train()


def add_eval_loss_hook(runner, val_dataloader, interval=1):
    """
    Helper function to add EvalLossHook to runner.
    
    Args:
        runner: MMCVRunner instance
        val_dataloader: Validation dataloader
        interval: Evaluation interval (epochs)
    """
    eval_loss_hook = EvalLossHook(val_dataloader, interval=interval)
    runner.register_hook(eval_loss_hook, priority='LOW')
