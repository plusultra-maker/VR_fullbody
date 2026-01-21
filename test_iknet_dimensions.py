"""
Test script to verify IKNet dimension compatibility with old checkpoints
"""
import torch
import sys
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.models.heads.body_joint_net_with_IKNet import IKNet

print("="*80)
print("Testing IKNet Dimension Compatibility")
print("="*80)

# Test 1: Old checkpoint without gender (gender_dim=0)
print("\n[Test 1] Old checkpoint (without gender)")
print("-" * 80)
old_config = {
    'hidden_dim': 512,
    'num_layers': 3,
    'num_body_joints': 29,
    'num_hand_joints': 16,
    'gender_dim': 0,  # No gender
}
iknet_old = IKNet(old_config)

# Create test inputs (batch_size=2)
batch_size = 2
shape = torch.randn(batch_size, 10)
body_joints_flat = torch.randn(batch_size, 29 * 3)  # 87
hand_joints_flat = torch.randn(batch_size, 16 * 3)  # 48

# Old format: Shape(10) + Joints(87/48) = 97/58
input_body_old = torch.cat([shape, body_joints_flat], dim=1)  # (2, 97)
input_lhand_old = torch.cat([shape, hand_joints_flat], dim=1)  # (2, 58)
input_rhand_old = torch.cat([shape, hand_joints_flat], dim=1)  # (2, 58)

print(f"Input dimensions:")
print(f"  Body:  {input_body_old.shape} (expected: [2, 97])")
print(f"  LHand: {input_lhand_old.shape} (expected: [2, 58])")
print(f"  RHand: {input_rhand_old.shape} (expected: [2, 58])")

try:
    pred_body, pred_lhand, pred_rhand = iknet_old(input_body_old, input_lhand_old, input_rhand_old)
    print(f"\n✅ Forward pass successful!")
    print(f"Output dimensions:")
    print(f"  Body:  {pred_body.shape} (expected: [2, 132])")
    print(f"  LHand: {pred_lhand.shape} (expected: [2, 45])")
    print(f"  RHand: {pred_rhand.shape} (expected: [2, 45])")
except Exception as e:
    print(f"\n❌ Forward pass failed: {e}")

# Test 2: New checkpoint with gender (gender_dim=2)
print("\n\n[Test 2] New checkpoint (with gender)")
print("-" * 80)
new_config = {
    'hidden_dim': 512,
    'num_layers': 3,
    'num_body_joints': 29,
    'num_hand_joints': 16,
    'gender_dim': 2,  # With gender
}
iknet_new = IKNet(new_config)

# New format: Shape(10) + Joints(87/48) + Gender(2) = 99/60
gender = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # Male, Female
input_body_new = torch.cat([shape, body_joints_flat, gender], dim=1)  # (2, 99)
input_lhand_new = torch.cat([shape, hand_joints_flat, gender], dim=1)  # (2, 60)
input_rhand_new = torch.cat([shape, hand_joints_flat, gender], dim=1)  # (2, 60)

print(f"Input dimensions:")
print(f"  Body:  {input_body_new.shape} (expected: [2, 99])")
print(f"  LHand: {input_lhand_new.shape} (expected: [2, 60])")
print(f"  RHand: {input_rhand_new.shape} (expected: [2, 60])")

try:
    pred_body, pred_lhand, pred_rhand = iknet_new(input_body_new, input_lhand_new, input_rhand_new)
    print(f"\n✅ Forward pass successful!")
    print(f"Output dimensions:")
    print(f"  Body:  {pred_body.shape} (expected: [2, 132])")
    print(f"  LHand: {pred_lhand.shape} (expected: [2, 45])")
    print(f"  RHand: {pred_rhand.shape} (expected: [2, 45])")
except Exception as e:
    print(f"\n❌ Forward pass failed: {e}")

# Test 3: Verify prepare_iknet_input with use_gender_in_iknet flag
print("\n\n[Test 3] prepare_iknet_input with use_gender_in_iknet flag")
print("-" * 80)

from mmpose.models.heads.body_joint_net_with_IKNet import BodyJointNetWithIKNet

# Create head with use_gender_in_iknet=False (for old checkpoint)
head_old = BodyJointNetWithIKNet(
    num_body_joints=25,
    num_hand_joints=15,
    iknet_checkpoint=None,
    use_gender_in_iknet=False,
)

# Create test joint inputs
body_joints_3d = torch.randn(2, 25, 3)
left_hand_joints_3d = torch.randn(2, 15, 3)
right_hand_joints_3d = torch.randn(2, 15, 3)
shape_param = torch.randn(2, 10)

input_body, input_lhand, input_rhand = head_old.prepare_iknet_input(
    shape_param, body_joints_3d, left_hand_joints_3d, right_hand_joints_3d, gender=None
)

print(f"With use_gender_in_iknet=False:")
print(f"  Body:  {input_body.shape} (expected: [2, 97])")
print(f"  LHand: {input_lhand.shape} (expected: [2, 58])")
print(f"  RHand: {input_rhand.shape} (expected: [2, 58])")

if input_body.shape[1] == 97 and input_lhand.shape[1] == 58:
    print("✅ Dimensions correct for old checkpoint!")
else:
    print("❌ Dimensions incorrect!")

# Create head with use_gender_in_iknet=True (for new checkpoint)
head_new = BodyJointNetWithIKNet(
    num_body_joints=25,
    num_hand_joints=15,
    iknet_checkpoint=None,
    use_gender_in_iknet=True,
)

input_body, input_lhand, input_rhand = head_new.prepare_iknet_input(
    shape_param, body_joints_3d, left_hand_joints_3d, right_hand_joints_3d, gender=None
)

print(f"\nWith use_gender_in_iknet=True:")
print(f"  Body:  {input_body.shape} (expected: [2, 99])")
print(f"  LHand: {input_lhand.shape} (expected: [2, 60])")
print(f"  RHand: {input_rhand.shape} (expected: [2, 60])")

if input_body.shape[1] == 99 and input_lhand.shape[1] == 60:
    print("✅ Dimensions correct for new checkpoint!")
else:
    print("❌ Dimensions incorrect!")

print("\n" + "="*80)
print("All tests completed!")
print("="*80)
