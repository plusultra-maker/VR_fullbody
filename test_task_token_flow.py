"""
Task Token Flow Diagnostic Script

This script traces task tokens through the entire pipeline to identify where they
lose variability across different input samples.

Pipeline stages:
1. Initial task tokens (learnable parameters in 3rd backbone)
2. After 3rd ViT (task tokens processed with 3rd view image)
3. After CrossViewFusion (task tokens fused with ego + 3rd features)
4. After SMPLX Head (final SMPLX parameters)

For each stage, we compute:
- Mean and std of task token values
- Variance across samples (to detect collapse)
- Min/max values
"""

import torch
import numpy as np
from mmcv import Config
from mmpose.models import build_posenet
from mmpose.datasets import build_dataset
from torch.utils.data import DataLoader
import os


def compute_token_stats(tokens, stage_name, sample_idx=None):
    """
    Compute statistics for task tokens.
    
    Args:
        tokens: (B, N_tokens, D) or (N_tokens, D)
        stage_name: Name of the pipeline stage
        sample_idx: Optional sample index for per-sample stats
    
    Returns:
        dict: Statistics dictionary
    """
    if tokens.dim() == 2:
        tokens = tokens.unsqueeze(0)  # (N, D) -> (1, N, D)
    
    B, N, D = tokens.shape
    
    # Flatten to (B, N*D) for cross-sample variance
    tokens_flat = tokens.reshape(B, -1)
    
    # Per-sample statistics
    per_sample_mean = tokens_flat.mean(dim=1)  # (B,)
    per_sample_std = tokens_flat.std(dim=1)    # (B,)
    per_sample_min = tokens_flat.min(dim=1)[0] # (B,)
    per_sample_max = tokens_flat.max(dim=1)[0] # (B,)
    
    # Cross-sample statistics (variance across samples)
    cross_sample_var = tokens_flat.var(dim=0).mean().item()  # Mean variance across all dimensions
    
    # Overall statistics
    overall_mean = tokens_flat.mean().item()
    overall_std = tokens_flat.std().item()
    overall_min = tokens_flat.min().item()
    overall_max = tokens_flat.max().item()
    
    stats = {
        'stage': stage_name,
        'shape': f'({B}, {N}, {D})',
        'per_sample_mean': per_sample_mean.cpu().numpy(),
        'per_sample_std': per_sample_std.cpu().numpy(),
        'per_sample_min': per_sample_min.cpu().numpy(),
        'per_sample_max': per_sample_max.cpu().numpy(),
        'cross_sample_var': cross_sample_var,  # ⭐ Key metric: if this is low, tokens collapsed
        'overall_mean': overall_mean,
        'overall_std': overall_std,
        'overall_min': overall_min,
        'overall_max': overall_max,
    }
    
    return stats


def print_stats(stats):
    """Pretty print statistics."""
    print(f"\n{'='*80}")
    print(f"Stage: {stats['stage']}")
    print(f"Shape: {stats['shape']}")
    print(f"{'-'*80}")
    print(f"Overall Statistics:")
    print(f"  Mean: {stats['overall_mean']:.6f}")
    print(f"  Std:  {stats['overall_std']:.6f}")
    print(f"  Min:  {stats['overall_min']:.6f}")
    print(f"  Max:  {stats['overall_max']:.6f}")
    print(f"{'-'*80}")
    print(f"Cross-Sample Variance (Key Metric): {stats['cross_sample_var']:.6f}")
    print(f"  ⭐ If this is LOW (<0.001), task tokens have COLLAPSED!")
    print(f"{'-'*80}")
    print(f"Per-Sample Statistics:")
    for i, (mean, std, min_val, max_val) in enumerate(zip(
        stats['per_sample_mean'], 
        stats['per_sample_std'],
        stats['per_sample_min'],
        stats['per_sample_max']
    )):
        print(f"  Sample {i}: mean={mean:.6f}, std={std:.6f}, min={min_val:.6f}, max={max_val:.6f}")
    print(f"{'='*80}\n")


def hook_task_tokens(model):
    """
    Add hooks to capture task tokens at each stage.
    
    Returns:
        dict: Dictionary to store captured tensors
    """
    captured = {}
    
    # Hook 1: Initial task tokens (from 3rd backbone)
    def hook_initial_tokens(module, input, output):
        # output = (image_tokens, task_tokens)
        if isinstance(output, tuple) and len(output) >= 2:
            captured['initial_task_tokens'] = output[1].detach().clone()
    
    # Hook 2: After CrossViewFusion
    def hook_after_fusion(module, input, output):
        captured['fused_task_tokens'] = output.detach().clone()
    
    # Hook 3: After SMPLX Head
    def hook_after_head(module, input, output):
        # output is a dict with SMPLX params
        captured['smplx_output'] = {k: v.detach().clone() for k, v in output.items()}
    
    # Register hooks
    handle1 = model.third_backbone.register_forward_hook(hook_initial_tokens)
    handle2 = model.fusion_neck.register_forward_hook(hook_after_fusion)
    handle3 = model.smplx_head.register_forward_hook(hook_after_head)
    
    return captured, [handle1, handle2, handle3]


def main():
    print("\n" + "="*80)
    print("Task Token Flow Diagnostic")
    print("="*80)
    
    # Load config
    config_path = 'configs/egofullbody/bedlam_dual_view_test.py'
    checkpoint_path = 'work_dirs/bedlam_dual_view_train/20251025_164421/epoch_40.pth'
    
    print(f"\nConfig: {config_path}")
    print(f"Checkpoint: {checkpoint_path}")
    
    cfg = Config.fromfile(config_path)
    
    # Build model
    print("\n[1/4] Building model...")
    model = build_posenet(cfg.model)
    
    # Load checkpoint
    print(f"[2/4] Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if present
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    model.cuda()
    
    # Build dataset
    print("[3/4] Loading validation dataset...")
    dataset = build_dataset(cfg.data.test)
    
    # Sample random indices
    num_samples = 5
    np.random.seed(42)
    sample_indices = np.random.choice(len(dataset), size=num_samples, replace=False)
    print(f"Randomly selected {num_samples} samples: {sample_indices.tolist()}")
    
    # Add hooks to capture task tokens
    captured, handles = hook_task_tokens(model)
    
    print("\n[4/4] Running inference and capturing task tokens...")
    print("="*80)
    
    all_stats = {
        'initial': [],
        'fused': [],
        'smplx': []
    }
    
    with torch.no_grad():
        for sample_idx in sample_indices:
            data = dataset[sample_idx]
            
            # Prepare batch
            pov_img = data['pov_img'].unsqueeze(0).cuda()
            third_img = data['third_img'].unsqueeze(0).cuda()
            
            # Handle DataContainer for img_metas
            from mmcv.parallel import DataContainer
            img_metas_raw = data['img_metas']
            if isinstance(img_metas_raw, DataContainer):
                img_metas_raw = img_metas_raw.data
            img_metas = [img_metas_raw]
            
            print(f"\n{'='*80}")
            print(f"Processing Sample {sample_idx}")
            print(f"POV image: {img_metas_raw.get('pov_image_file', 'N/A')}")
            print(f"3rd image: {img_metas_raw.get('third_image_file', 'N/A')}")
            print(f"{'='*80}")
            
            # Clear captured data
            captured.clear()
            
            # Forward pass
            _ = model(pov_img, third_img, img_metas=img_metas, return_loss=False)
            
            # Check if tokens were captured
            if 'initial_task_tokens' in captured:
                stats = compute_token_stats(
                    captured['initial_task_tokens'], 
                    f"Initial Task Tokens (Sample {sample_idx})"
                )
                all_stats['initial'].append(captured['initial_task_tokens'])
                print_stats(stats)
            else:
                print(f"⚠️ Warning: Initial task tokens not captured!")
            
            if 'fused_task_tokens' in captured:
                stats = compute_token_stats(
                    captured['fused_task_tokens'], 
                    f"Fused Task Tokens (Sample {sample_idx})"
                )
                all_stats['fused'].append(captured['fused_task_tokens'])
                print_stats(stats)
            else:
                print(f"⚠️ Warning: Fused task tokens not captured!")
            
            if 'smplx_output' in captured:
                # Analyze SMPLX output parameters
                smplx = captured['smplx_output']
                print(f"\n{'='*80}")
                print(f"SMPLX Output (Sample {sample_idx})")
                print(f"{'='*80}")
                for key, value in smplx.items():
                    print(f"{key}: shape={value.shape}, mean={value.mean():.6f}, std={value.std():.6f}, min={value.min():.6f}, max={value.max():.6f}")
                print(f"{'='*80}\n")
    
    # Remove hooks
    for handle in handles:
        handle.remove()
    
    # Cross-sample analysis
    print("\n" + "="*80)
    print("CROSS-SAMPLE ANALYSIS (Key Diagnostic)")
    print("="*80)
    
    for stage_name, token_list in all_stats.items():
        if len(token_list) > 0:
            # Stack all samples: (num_samples, N_tokens, D)
            tokens_all = torch.stack(token_list, dim=0)  # (S, 1, N, D) -> squeeze -> (S, N, D)
            tokens_all = tokens_all.squeeze(1)  # Remove batch dimension
            
            S, N, D = tokens_all.shape
            
            # Compute variance across samples for each (token, dim) position
            token_variance = tokens_all.var(dim=0)  # (N, D)
            mean_variance = token_variance.mean().item()
            std_variance = token_variance.std().item()
            min_variance = token_variance.min().item()
            max_variance = token_variance.max().item()
            
            # Compute how many dimensions have near-zero variance (collapsed)
            collapsed_threshold = 1e-6
            num_collapsed = (token_variance < collapsed_threshold).sum().item()
            total_dims = N * D
            collapsed_pct = 100.0 * num_collapsed / total_dims
            
            print(f"\n{'-'*80}")
            print(f"Stage: {stage_name.upper()}")
            print(f"{'-'*80}")
            print(f"Token Shape: ({N} tokens, {D} dims)")
            print(f"Number of samples: {S}")
            print(f"\nCross-Sample Variance Statistics:")
            print(f"  Mean variance: {mean_variance:.6f}")
            print(f"  Std variance:  {std_variance:.6f}")
            print(f"  Min variance:  {min_variance:.6f}")
            print(f"  Max variance:  {max_variance:.6f}")
            print(f"\nCollapsed Dimensions (variance < {collapsed_threshold}):")
            print(f"  Count: {num_collapsed} / {total_dims} ({collapsed_pct:.2f}%)")
            
            if collapsed_pct > 50:
                print(f"  ⚠️⚠️⚠️ CRITICAL: >50% dimensions collapsed! Task tokens lost variability!")
            elif collapsed_pct > 10:
                print(f"  ⚠️ WARNING: >10% dimensions collapsed! Task tokens partially collapsed!")
            else:
                print(f"  ✅ GOOD: <10% dimensions collapsed. Task tokens maintain variability.")
            
            # Show per-token variance statistics
            per_token_var = token_variance.mean(dim=1)  # (N,) - average variance per token
            print(f"\nPer-Token Variance (averaged across {D} dims):")
            for i, var in enumerate(per_token_var):
                token_type = "unknown"
                if i == 0:
                    token_type = "shape"
                elif 1 <= i < 19:
                    token_type = f"body_pose_{i-1}"
                elif i == 19:
                    token_type = "left_hand"
                elif i == 20:
                    token_type = "right_hand"
                
                status = "✅" if var > collapsed_threshold else "❌"
                print(f"  Token {i:2d} ({token_type:20s}): {var:.6f} {status}")
            
            print(f"{'-'*80}")
    
    print("\n" + "="*80)
    print("Diagnostic Complete!")
    print("="*80)
    print("\nKey Findings:")
    print("1. Check 'Cross-Sample Variance' for each stage")
    print("2. If variance is very low (<0.001), task tokens have collapsed at that stage")
    print("3. Compare initial vs fused task tokens to identify where collapse occurs")
    print("4. Check per-token variance to see which tokens are affected")
    print("\nInterpretation:")
    print("- If INITIAL tokens have low variance → Task token initialization problem")
    print("- If FUSED tokens have low variance but initial is OK → Fusion/ViT problem")
    print("- If SMPLX output is identical across samples → Head problem or upstream collapse")
    print("="*80 + "\n")


if __name__ == '__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '3'
    
    # Activate conda environment (assumed already activated)
    print("Note: Make sure conda environment 'VR_egowholemocap' is activated!")
    print("Run: conda activate VR_egowholemocap\n")
    
    main()
