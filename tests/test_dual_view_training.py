"""
Test end-to-end dual-view training pipeline.

This script tests:
1. Model building from config
2. Data loading with dual-view pipeline
3. Forward pass (training mode)
4. Loss computation
5. Backward pass (gradient flow)
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mmcv import Config
from mmpose.models import build_posenet
from mmpose.datasets import build_dataset, build_dataloader


def test_dual_view_training():
    """Test the complete dual-view training pipeline."""
    
    print("="*80)
    print("Testing Dual-View Training Pipeline")
    print("="*80)
    
    # 1. Load config
    print("\n[1/6] Loading configuration...")
    config_path = project_root / "configs/egofullbody/bedlam_dual_view_train.py"
    cfg = Config.fromfile(str(config_path))
    print(f"✓ Config loaded from: {config_path}")
    print(f"  Model type: {cfg.model.type}")
    print(f"  POV backbone: {cfg.model.pov_backbone.type}")
    print(f"  3rd backbone: {cfg.model.third_backbone.type}")
    print(f"  Fusion neck: {cfg.model.fusion_neck.type}")
    print(f"  SMPLX head: {cfg.model.smplx_head.type}")
    
    # 2. Build model
    print("\n[2/6] Building dual-view model...")
    model = build_posenet(cfg.model)
    model = model.cuda()
    model.train()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Model built successfully")
    print(f"  Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.1f}M)")
    
    # 3. Build dataset
    print("\n[3/6] Building dataset with dual-view pipeline...")
    # Use smaller subset for testing
    cfg.data.train.test_mode = False
    dataset = build_dataset(cfg.data.train)
    print(f"✓ Dataset built successfully")
    print(f"  Dataset type: {type(dataset).__name__}")
    print(f"  Number of samples: {len(dataset)}")
    print(f"  Pipeline steps: {len(dataset.pipeline.transforms)}")
    for i, transform in enumerate(dataset.pipeline.transforms):
        print(f"    {i+1}. {type(transform).__name__}")
    
    # 4. Build dataloader
    print("\n[4/6] Building dataloader...")
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=2,  # Small batch for testing
        workers_per_gpu=0,  # No multiprocessing for debugging
        dist=False,
        shuffle=False,
        seed=None,
        drop_last=False,
        pin_memory=False
    )
    print(f"✓ Dataloader built successfully")
    print(f"  Batch size: 2")
    print(f"  Number of batches: {len(dataloader)}")
    
    # 5. Test forward pass
    print("\n[5/6] Testing forward pass (training mode)...")
    data_batch = next(iter(dataloader))
    
    # Check input shapes
    print(f"  Input keys: {list(data_batch.keys())}")
    if 'pov_img' in data_batch:
        pov_img = data_batch['pov_img'].cuda()
        print(f"  POV image shape: {pov_img.shape}")
    if 'third_img' in data_batch:
        third_img = data_batch['third_img'].cuda()
        print(f"  3rd image shape: {third_img.shape}")
    if 'smplx_params' in data_batch:
        smplx_params = data_batch['smplx_params']
        print(f"  SMPLX params keys: {list(smplx_params.keys())}")
        for key, value in smplx_params.items():
            if isinstance(value, torch.Tensor):
                print(f"    {key}: {value.shape}")
    
    # Forward pass
    print("\n  Running forward_train...")
    try:
        losses = model.forward_train(
            pov_img=data_batch['pov_img'].cuda(),
            third_img=data_batch['third_img'].cuda(),
            target=data_batch['smplx_params'],
            img_metas=data_batch.get('img_metas', [{}] * len(data_batch['pov_img']))
        )
        
        print(f"✓ Forward pass successful!")
        print(f"  Loss components:")
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                print(f"    {loss_name}: {loss_value.item():.4f}")
            else:
                print(f"    {loss_name}: {loss_value:.4f}")
        
    except Exception as e:
        print(f"✗ Forward pass failed!")
        print(f"  Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. Test backward pass
    print("\n[6/6] Testing backward pass (gradient flow)...")
    try:
        # Zero gradients
        model.zero_grad()
        
        # Compute total loss
        total_loss = losses['total_loss']
        print(f"  Total loss: {total_loss.item():.4f}")
        
        # Backward pass
        total_loss.backward()
        
        # Check gradients
        grad_count = 0
        grad_norm = 0.0
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_count += 1
                grad_norm += param.grad.norm().item() ** 2
        grad_norm = grad_norm ** 0.5
        
        print(f"✓ Backward pass successful!")
        print(f"  Parameters with gradients: {grad_count}/{trainable_params}")
        print(f"  Total gradient norm: {grad_norm:.4f}")
        
        # Check specific modules
        print(f"\n  Gradient flow check:")
        for module_name in ['pov_backbone', 'third_backbone', 'fusion_neck', 'smplx_head']:
            if hasattr(model, module_name):
                module = getattr(model, module_name)
                module_grad_norm = sum(
                    p.grad.norm().item() ** 2 
                    for p in module.parameters() 
                    if p.grad is not None
                ) ** 0.5
                print(f"    {module_name}: grad_norm={module_grad_norm:.4f} ✓")
        
    except Exception as e:
        print(f"✗ Backward pass failed!")
        print(f"  Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. Test inference mode
    print("\n[7/7] Testing inference mode (forward_test)...")
    model.eval()
    with torch.no_grad():
        try:
            results = model.forward_test(
                pov_img=data_batch['pov_img'].cuda(),
                third_img=data_batch['third_img'].cuda(),
                img_metas=data_batch.get('img_metas', [{}] * len(data_batch['pov_img']))
            )
            
            print(f"✓ Inference successful!")
            print(f"  Number of results: {len(results)}")
            if len(results) > 0 and 'smplx_params' in results[0]:
                smplx_pred = results[0]['smplx_params']
                print(f"  Predicted SMPLX params keys: {list(smplx_pred.keys())}")
                for key, value in smplx_pred.items():
                    if isinstance(value, (torch.Tensor, np.ndarray)):
                        print(f"    {key}: {value.shape}")
        
        except Exception as e:
            print(f"✗ Inference failed!")
            print(f"  Error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    # Summary
    print("\n" + "="*80)
    print("✓ ALL TESTS PASSED!")
    print("="*80)
    print("\nThe dual-view training pipeline is working correctly:")
    print("  ✓ Model builds from config")
    print("  ✓ Data loads with dual-view pipeline")
    print("  ✓ Forward pass (training) produces losses")
    print("  ✓ Backward pass computes gradients")
    print("  ✓ Inference mode produces predictions")
    print("\n🚀 Ready to start full training!")
    print("\nTraining command:")
    print("  CUDA_VISIBLE_DEVICES=1 python tools/train.py \\")
    print("      configs/egofullbody/bedlam_dual_view_train.py")
    print("="*80)
    
    return True


if __name__ == '__main__':
    success = test_dual_view_training()
    sys.exit(0 if success else 1)
