"""
Test script for the new joint-based dual-view pipeline

This script verifies:
1. Model can be instantiated from config
2. Forward pass works correctly
3. Losses are computed properly
4. Output format is correct
"""

import torch
import sys
import os

# Add project root to path
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

def test_body_joint_net():
    """Test BodyJointNet head independently."""
    print("\n" + "="*80)
    print("Test 1: BodyJointNet Head")
    print("="*80)
    
    from mmpose.models.heads import BodyJointNet
    
    # Create head
    head = BodyJointNet(
        feat_dim=768,
        hidden_dim=512,
        num_shape_tokens=1,
        num_body_pose_tokens=1,
        num_left_hand_tokens=1,
        num_right_hand_tokens=1,
        dropout=0.1,
        loss_weight_shape=0.1,
        loss_weight_joint_body=1.0,
        loss_weight_joint_left_hand=1.0,
        loss_weight_joint_right_hand=1.0,
    )
    
    print(f"✅ BodyJointNet instantiated successfully")
    
    # Test forward pass
    batch_size = 2
    num_tokens = 4  # shape + body_pose + left_hand + right_hand
    fused_tokens = torch.randn(batch_size, num_tokens, 768)
    
    output = head(fused_tokens)
    
    print(f"✅ Forward pass successful")
    print(f"   Output keys: {list(output.keys())}")
    print(f"   Shape: {output['shape'].shape}")
    print(f"   Body joints: {output['body_joints_3d'].shape}")
    print(f"   Left hand joints: {output['left_hand_joints_3d'].shape}")
    print(f"   Right hand joints: {output['right_hand_joints_3d'].shape}")
    
    # Test loss computation
    target = {
        'shape': torch.randn(batch_size, 10),
    }
    target_joints_body = torch.randn(batch_size, 25, 3)
    target_joints_left = torch.randn(batch_size, 15, 3)
    target_joints_right = torch.randn(batch_size, 15, 3)
    
    losses = head.get_loss(
        output, target,
        target_joints_3d_body=target_joints_body,
        target_joints_3d_left_hand=target_joints_left,
        target_joints_3d_right_hand=target_joints_right
    )
    
    print(f"✅ Loss computation successful")
    print(f"   Loss keys: {list(losses.keys())}")
    for key, value in losses.items():
        print(f"   {key}: {value.item():.4f}")
    
    return True


def test_dual_view_joint_pose():
    """Test DualViewJointPose detector."""
    print("\n" + "="*80)
    print("Test 2: DualViewJointPose Detector")
    print("="*80)
    
    from mmcv import Config
    
    # Load config
    config_path = '/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_joint_train.py'
    cfg = Config.fromfile(config_path)
    
    print(f"✅ Config loaded from {config_path}")
    
    # Build model
    from mmpose.models import build_posenet
    
    try:
        model = build_posenet(cfg.model)
        print(f"✅ DualViewJointPose instantiated successfully")
        print(f"   Model type: {type(model).__name__}")
        print(f"   Has pov_backbone: {hasattr(model, 'pov_backbone')}")
        print(f"   Has third_backbone: {hasattr(model, 'third_backbone')}")
        print(f"   Has fusion_neck: {hasattr(model, 'fusion_neck')}")
        print(f"   Has joint_head: {hasattr(model, 'joint_head')}")
    except Exception as e:
        print(f"❌ Failed to instantiate model: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test forward pass (dummy data)
    batch_size = 2
    pov_img = torch.randn(batch_size, 3, 256, 256)
    third_img = torch.randn(batch_size, 3, 256, 192)
    
    # Create dummy target
    target = {
        'shape': torch.randn(batch_size, 10),
        'betas': torch.randn(batch_size, 10),  # Alternative key
    }
    
    # Create dummy img_metas
    img_metas = [
        {
            'pov_image_file': f'test_pov_{i}.jpg',
            'third_image_file': f'test_third_{i}.jpg',
            'smplx_body_joints': torch.randn(25, 3).numpy(),
            'left_hand_local_joints': torch.randn(15, 3).numpy(),
            'right_hand_local_joints': torch.randn(15, 3).numpy(),
        }
        for i in range(batch_size)
    ]
    
    # Test training forward
    try:
        model.eval()  # Set to eval mode first
        with torch.no_grad():
            losses = model.forward(
                pov_img, third_img,
                target=target,
                img_metas=img_metas,
                return_loss=True
            )
        
        print(f"✅ Training forward pass successful")
        print(f"   Loss keys: {list(losses.keys())}")
        for key, value in losses.items():
            if isinstance(value, torch.Tensor):
                print(f"   {key}: {value.item():.4f}")
    except Exception as e:
        print(f"❌ Training forward failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test inference forward
    try:
        with torch.no_grad():
            results = model.forward(
                pov_img, third_img,
                img_metas=img_metas,
                return_loss=False
            )
        
        print(f"✅ Inference forward pass successful")
        print(f"   Result keys: {list(results.keys())}")
        if 'body_joints_3d' in results:
            print(f"   Body joints shape: {results['body_joints_3d'].shape}")
        if 'left_hand_joints_3d' in results:
            print(f"   Left hand joints shape: {results['left_hand_joints_3d'].shape}")
        if 'right_hand_joints_3d' in results:
            print(f"   Right hand joints shape: {results['right_hand_joints_3d'].shape}")
    except Exception as e:
        print(f"❌ Inference forward failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_config_validity():
    """Test if config file is valid."""
    print("\n" + "="*80)
    print("Test 3: Config Validity")
    print("="*80)
    
    from mmcv import Config
    
    config_path = '/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_joint_train.py'
    
    try:
        cfg = Config.fromfile(config_path)
        print(f"✅ Config is valid")
        
        # Check key components
        print(f"\n   Model type: {cfg.model.type}")
        print(f"   Joint head type: {cfg.model.joint_head.type}")
        print(f"   Task tokens: {cfg.model.task_tokens_cfg}")
        print(f"   Loss weights:")
        print(f"     - Shape: {cfg.model.joint_head.loss_weight_shape}")
        print(f"     - Body joints: {cfg.model.joint_head.loss_weight_joint_body}")
        print(f"     - Left hand: {cfg.model.joint_head.loss_weight_joint_left_hand}")
        print(f"     - Right hand: {cfg.model.joint_head.loss_weight_joint_right_hand}")
        
        return True
    except Exception as e:
        print(f"❌ Config is invalid: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("Testing Joint-Based Dual-View Pipeline")
    print("="*80)
    
    results = []
    
    # Test 1: BodyJointNet head
    try:
        results.append(("BodyJointNet", test_body_joint_net()))
    except Exception as e:
        print(f"❌ Test 1 failed with exception: {e}")
        results.append(("BodyJointNet", False))
    
    # Test 2: DualViewJointPose detector
    try:
        results.append(("DualViewJointPose", test_dual_view_joint_pose()))
    except Exception as e:
        print(f"❌ Test 2 failed with exception: {e}")
        results.append(("DualViewJointPose", False))
    
    # Test 3: Config validity
    try:
        results.append(("Config", test_config_validity()))
    except Exception as e:
        print(f"❌ Test 3 failed with exception: {e}")
        results.append(("Config", False))
    
    # Summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name}: {status}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n🎉 All tests passed! The joint-based pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Train the model:")
        print("   python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train.py")
        print("2. Or use distributed training:")
        print("   bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_joint_train.py 4")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
