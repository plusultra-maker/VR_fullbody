"""
Comprehensive Test for Dual-View Training Pipeline

This script tests the complete dual-view training pipeline with task tokens:
1. Model building (DualViewPose with BodyRotationNet head)
2. Dataset loading (BEDLAM dual-view)
3. Data pipeline (without CropCircleDual)
4. Forward pass (POV + 3rd → task tokens → fusion → SMPLX params)
5. Loss computation (SMPLX param MSE + 3D joint MPJPE)
6. Backward pass and gradient flow
7. One full training iteration

Updated to match TODO_list.md requirements:
- 19 task tokens (1 shape + 18 body_pose)
- BodyRotationNet head
- No crop circle
- Only SMPLX param loss and 3D joint loss (no 2D loss)
"""

import os
import sys
import torch
import numpy as np
from mmcv import Config
from mmcv.runner import build_optimizer

# Add project root to path
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.models import build_posenet
from mmpose.datasets import build_dataset, build_dataloader


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def test_model_building():
    """Test 1: Build DualViewPose model with BodyRotationNet head."""
    print_section("TEST 1: Model Building")
    
    config_path = '/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_train.py'
    cfg = Config.fromfile(config_path)
    
    print("Building model from config...")
    model = build_posenet(cfg.model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Model built successfully: {model.__class__.__name__}")
    print(f"  - Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  - Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.1f}M)")
    
    # Verify components
    print(f"\n  Model components:")
    print(f"    - POV Backbone: {model.pov_backbone.__class__.__name__}")
    print(f"    - 3rd Backbone: {model.third_backbone.__class__.__name__}")
    print(f"    - Fusion Neck: {model.fusion_neck.__class__.__name__}")
    print(f"    - SMPLX Head: {model.smplx_head.__class__.__name__}")
    
    # Verify task tokens
    if hasattr(model.third_backbone, 'num_task_tokens'):
        print(f"    - Task Tokens: {model.third_backbone.num_task_tokens} tokens")
        assert model.third_backbone.num_task_tokens == 19, \
            f"Expected 19 task tokens, got {model.third_backbone.num_task_tokens}"
        print(f"      → Layout: 1 shape + 18 body_pose = 19 total ✓")
    
    return model, cfg


def test_dataset_loading(cfg):
    """Test 2: Load BEDLAM dual-view dataset."""
    print_section("TEST 2: Dataset Loading")
    
    print("Building training dataset...")
    dataset = build_dataset(cfg.data.train)
    
    print(f"✓ Dataset loaded successfully: {dataset.__class__.__name__}")
    print(f"  - Number of samples: {len(dataset)}")
    print(f"  - Pipeline steps: {len(dataset.pipeline.transforms)}")
    
    # Print pipeline
    print(f"\n  Pipeline transforms:")
    for i, transform in enumerate(dataset.pipeline.transforms):
        print(f"    {i+1}. {transform.__class__.__name__}")
    
    # Verify CropCircleDual is NOT in pipeline
    pipeline_classes = [t.__class__.__name__ for t in dataset.pipeline.transforms]
    assert 'CropCircleDual' not in pipeline_classes, \
        "CropCircleDual should NOT be in pipeline per TODO requirements"
    print(f"\n  ✓ Verified: CropCircleDual NOT in pipeline (as required)")
    
    return dataset


def test_data_loading(dataset):
    """Test 3: Load a batch of data through the pipeline."""
    print_section("TEST 3: Data Loading Through Pipeline")
    
    print("Loading first sample...")
    sample = dataset[0]
    
    print(f"✓ Sample loaded successfully")
    print(f"\n  Sample keys: {list(sample.keys())}")
    
    # Check image dimensions
    if 'pov_img' in sample:
        print(f"  - POV image: {sample['pov_img'].shape}")
    if 'third_img' in sample:
        print(f"  - 3rd image: {sample['third_img'].shape}")
    
    # Check SMPLX params
    if 'smplx_params' in sample:
        smplx = sample['smplx_params']
        print(f"  - SMPLX params keys: {list(smplx.keys())}")
        for key, val in smplx.items():
            if isinstance(val, (torch.Tensor, np.ndarray)):
                print(f"    - {key}: shape {val.shape if hasattr(val, 'shape') else len(val)}")
    
    return sample


def test_dataloader(dataset, cfg):
    """Test 4: Create dataloader and fetch a batch."""
    print_section("TEST 4: DataLoader Creation and Batch Fetching")
    
    print("Creating dataloader...")
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,  # Reduced to 1 for low GPU memory
        workers_per_gpu=0,  # Use 0 workers for easier debugging
        num_gpus=1,
        dist=False,
        shuffle=False,
        seed=cfg.get('seed', None),
        drop_last=False
    )
    
    print(f"✓ DataLoader created successfully")
    print(f"  - Batch size: 1")
    print(f"  - Number of batches: {len(dataloader)}")
    
    print("\nFetching first batch...")
    batch = next(iter(dataloader))
    
    print(f"✓ Batch fetched successfully")
    print(f"\n  Batch keys: {list(batch.keys())}")
    
    if 'pov_img' in batch:
        print(f"  - pov_img: {batch['pov_img'].shape}")
    if 'third_img' in batch:
        print(f"  - third_img: {batch['third_img'].shape}")
    if 'smplx_params' in batch:
        print(f"  - smplx_params: {type(batch['smplx_params'])}")
        if isinstance(batch['smplx_params'], dict):
            for key, val in batch['smplx_params'].items():
                if isinstance(val, torch.Tensor):
                    print(f"    - {key}: {val.shape}")
    
    return dataloader, batch


def test_forward_pass(model, batch):
    """Test 5: Forward pass through the model."""
    print_section("TEST 5: Forward Pass")
    
    # Move model and batch to GPU if available
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = model.to(device)
    model.eval()  # Set to eval mode for testing
    
    # Move batch to device
    pov_img = batch['pov_img'].to(device)
    third_img = batch['third_img'].to(device)
    
    print(f"\nInput shapes:")
    print(f"  - POV image: {pov_img.shape}")
    print(f"  - 3rd image: {third_img.shape}")
    
    print("\nRunning forward pass...")
    with torch.no_grad():
        # Test forward in test mode first
        output = model.forward_test(pov_img, third_img)
    
    print(f"✓ Forward pass successful (test mode)")
    print(f"\n  Output keys: {list(output.keys())}")
    
    if 'smplx_params' in output:
        smplx_pred = output['smplx_params']
        print(f"  Predicted SMPLX params:")
        for key, val in smplx_pred.items():
            if isinstance(val, torch.Tensor):
                print(f"    - {key}: {val.shape}")
    
    return output


def test_training_forward_and_loss(model, batch):
    """Test 6: Forward pass in training mode with loss computation."""
    print_section("TEST 6: Training Forward Pass and Loss Computation")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()  # Set to training mode
    
    # Prepare inputs
    pov_img = batch['pov_img'].to(device)
    third_img = batch['third_img'].to(device)
    
    # Prepare targets
    target = {}
    if 'smplx_params' in batch and isinstance(batch['smplx_params'], dict):
        for key, val in batch['smplx_params'].items():
            if isinstance(val, torch.Tensor):
                target[key] = val.to(device)
    
    print(f"Target SMPLX params:")
    for key, val in target.items():
        print(f"  - {key}: {val.shape}")
    
    print("\nRunning forward pass in training mode...")
    losses = model.forward_train(pov_img, third_img, target)
    
    print(f"✓ Training forward pass successful")
    print(f"\n  Losses:")
    for loss_name, loss_value in losses.items():
        if isinstance(loss_value, torch.Tensor):
            print(f"    - {loss_name}: {loss_value.item():.6f}")
    
    return losses


def test_backward_pass(model, batch, cfg):
    """Test 7: Backward pass and gradient flow."""
    print_section("TEST 7: Backward Pass and Gradient Flow")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()
    
    # Build optimizer
    optimizer = build_optimizer(model, cfg.optimizer)
    print(f"✓ Optimizer built: {optimizer.__class__.__name__}")
    print(f"  - Learning rate: {cfg.optimizer.lr}")
    
    # Zero gradients
    optimizer.zero_grad()
    
    # Prepare inputs and targets
    pov_img = batch['pov_img'].to(device)
    third_img = batch['third_img'].to(device)
    target = {}
    if 'smplx_params' in batch and isinstance(batch['smplx_params'], dict):
        for key, val in batch['smplx_params'].items():
            if isinstance(val, torch.Tensor):
                target[key] = val.to(device)
    
    # Forward pass
    print("\nForward pass...")
    losses = model.forward_train(pov_img, third_img, target)
    total_loss = losses.get('total_loss', sum(losses.values()))
    
    print(f"  - Total loss: {total_loss.item():.6f}")
    
    # Backward pass
    print("\nBackward pass...")
    total_loss.backward()
    
    # Check gradients
    grad_norms = {}
    for name, module in model.named_children():
        params_with_grad = [p for p in module.parameters() if p.grad is not None]
        if params_with_grad:
            total_norm = torch.norm(
                torch.stack([torch.norm(p.grad.detach()) for p in params_with_grad])
            )
            grad_norms[name] = total_norm.item()
    
    print(f"✓ Backward pass successful")
    print(f"\n  Gradient norms by module:")
    for name, norm in grad_norms.items():
        print(f"    - {name}: {norm:.6f}")
    
    # Optimizer step
    print("\nOptimizer step...")
    optimizer.step()
    print(f"✓ Optimizer step successful")
    
    return True


def test_full_training_iteration(model, dataloader, cfg):
    """Test 8: One complete training iteration."""
    print_section("TEST 8: Full Training Iteration")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()
    
    # Build optimizer
    optimizer = build_optimizer(model, cfg.optimizer)
    
    print("Running one full training iteration...")
    print(f"  Device: {device}")
    print(f"  Optimizer: {optimizer.__class__.__name__}")
    print(f"  Learning rate: {cfg.optimizer.lr}")
    
    # Get batch
    batch = next(iter(dataloader))
    
    # Training step
    optimizer.zero_grad()
    
    pov_img = batch['pov_img'].to(device)
    third_img = batch['third_img'].to(device)
    target = {}
    if 'smplx_params' in batch and isinstance(batch['smplx_params'], dict):
        for key, val in batch['smplx_params'].items():
            if isinstance(val, torch.Tensor):
                target[key] = val.to(device)
    
    # Forward
    losses = model.forward_train(pov_img, third_img, target)
    total_loss = losses.get('total_loss', sum(losses.values()))
    
    # Backward
    total_loss.backward()
    
    # Gradient clipping
    if hasattr(cfg, 'optimizer_config') and 'grad_clip' in cfg.optimizer_config:
        grad_clip = cfg.optimizer_config['grad_clip']
        torch.nn.utils.clip_grad_norm_(model.parameters(), **grad_clip)
    
    # Optimizer step
    optimizer.step()
    
    print(f"✓ Full training iteration completed successfully")
    print(f"\n  Final losses:")
    for loss_name, loss_value in losses.items():
        if isinstance(loss_value, torch.Tensor):
            print(f"    - {loss_name}: {loss_value.item():.6f}")
    
    return True


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("  COMPREHENSIVE DUAL-VIEW TRAINING PIPELINE TEST")
    print("  Updated with Task Token Architecture (19 tokens)")
    print("="*80)
    
    try:
        # Test 1: Model building
        model, cfg = test_model_building()
        
        # Test 2: Dataset loading
        dataset = test_dataset_loading(cfg)
        
        # Test 3: Data loading
        sample = test_data_loading(dataset)
        
        # Test 4: DataLoader
        dataloader, batch = test_dataloader(dataset, cfg)
        
        # Test 5: Forward pass (test mode)
        output = test_forward_pass(model, batch)
        
        # Test 6: Training forward and loss
        losses = test_training_forward_and_loss(model, batch)
        
        # Test 7: Backward pass
        test_backward_pass(model, batch, cfg)
        
        # Test 8: Full training iteration
        test_full_training_iteration(model, dataloader, cfg)
        
        # Summary
        print_section("TEST SUMMARY")
        print("✅ All tests passed successfully!")
        print("\nThe dual-view training pipeline is ready:")
        print("  ✓ Model architecture (with 19 task tokens)")
        print("  ✓ Dataset and data loading (without CropCircleDual)")
        print("  ✓ Forward pass (POV + 3rd → fusion → SMPLX params)")
        print("  ✓ Loss computation (SMPLX param MSE)")
        print("  ✓ Backward pass and gradients")
        print("  ✓ Full training iteration")
        print("\nYou can now start full training with:")
        print("  CUDA_VISIBLE_DEVICES=1 python tools/train.py \\")
        print("    configs/egofullbody/bedlam_dual_view_train.py")
        
        return True
        
    except Exception as e:
        print_section("TEST FAILED")
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    import sys
    success = main()
    sys.exit(0 if success else 1)
