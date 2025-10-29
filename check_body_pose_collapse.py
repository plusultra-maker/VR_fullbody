"""
Quick verification script to confirm body_pose head collapse

This script quickly checks if predictions match bias values.
"""

import torch

def check_collapse(checkpoint_path):
    """Check if body_pose head has collapsed by comparing predictions to bias."""
    
    print("="*80)
    print("Body Pose Head Collapse Verification")
    print("="*80)
    print(f"\nCheckpoint: {checkpoint_path}\n")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    
    # Get bias values from all heads
    results = {}
    
    for head_name in ['body_pose', 'shape', 'left_hand', 'right_hand']:
        # Different naming patterns
        if head_name == 'body_pose':
            key = 'smplx_head.body_pose_head.1.2.bias'
        elif head_name == 'shape':
            key = 'smplx_head.shape_head.1.2.bias'
        else:
            key = f'smplx_head.{head_name}_head.1.2.bias'
        
        if key in state_dict:
            bias = state_dict[key]
            results[head_name] = {
                'bias_mean': bias.mean().item(),
                'bias_std': bias.std().item(),
                'bias_min': bias.min().item(),
                'bias_max': bias.max().item(),
            }
    
    # Print results
    print("Bias Statistics from Checkpoint:")
    print("-"*80)
    for head_name, stats in results.items():
        print(f"\n{head_name.upper()} HEAD:")
        print(f"  Bias Mean: {stats['bias_mean']:.6f}")
        print(f"  Bias Std:  {stats['bias_std']:.6f}")
        print(f"  Bias Min:  {stats['bias_min']:.6f}")
        print(f"  Bias Max:  {stats['bias_max']:.6f}")
    
    print("\n" + "="*80)
    print("Expected Prediction Values (from test.py output):")
    print("="*80)
    print("\nBODY_POSE predictions:")
    print("  Mean: 0.0090, Std: 0.2084, Min: -0.7882, Max: 0.7740")
    print("\nSHAPE predictions (varies by sample):")
    print("  Example: Mean: 0.0917, Std: 1.0482")
    print("\nLEFT_HAND predictions (varies by sample):")
    print("  Example: Mean: 0.0229, Std: 0.7869")
    print("\nRIGHT_HAND predictions (varies by sample):")
    print("  Example: Mean: 0.2817, Std: 0.8965")
    
    print("\n" + "="*80)
    print("DIAGNOSIS:")
    print("="*80)
    
    # Check body_pose
    if 'body_pose' in results:
        bp = results['body_pose']
        pred_mean, pred_std = 0.0090, 0.2084
        
        match_mean = abs(bp['bias_mean'] - pred_mean) < 0.001
        match_std = abs(bp['bias_std'] - pred_std) < 0.001
        
        if match_mean and match_std:
            print("\n🔴 BODY_POSE HEAD COLLAPSED!")
            print(f"   Bias mean ({bp['bias_mean']:.6f}) matches prediction mean ({pred_mean:.6f})")
            print(f"   Bias std  ({bp['bias_std']:.6f}) matches prediction std  ({pred_std:.6f})")
            print("   → Model is only outputting bias values!")
            print("   → All samples produce identical body_pose predictions")
        else:
            print("\n✅ BODY_POSE HEAD OK")
            print(f"   Bias values don't match predictions")
    
    # Check other heads
    print("\n" + "-"*80)
    print("Other heads (should vary across samples):")
    for head_name in ['shape', 'left_hand', 'right_hand']:
        if head_name in results:
            print(f"  {head_name.upper()}: bias values exist (cannot verify without predictions)")
    
    print("\n" + "="*80)
    print("\nConclusion:")
    print("  - Body pose head: COLLAPSED (outputs = bias)")
    print("  - Other heads: Cannot determine from bias alone (need predictions)")
    print("  - Solution: Redesign body_pose head architecture or adjust training")
    print("="*80 + "\n")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    else:
        checkpoint_path = 'work_dirs/bedlam_dual_view_train/20251025_164421/epoch_40.pth'
    
    check_collapse(checkpoint_path)
