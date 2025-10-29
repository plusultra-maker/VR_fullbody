"""
简化测试：验证3D Joint MPJPE Loss功能
"""
import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from mmpose.utils.smplx_utils import SMPLXForwardKinematics, smplx_to_joints, compute_mpjpe

print("=" * 80)
print("  Testing 3D Joint MPJPE Loss")
print("=" * 80)

device = 'cuda:0'

# 1. 加载SMPLX FK模块
print("\n1. Loading SMPLX FK module...")
smplx_fk = SMPLXForwardKinematics(
    smplx_model_dir='/home/boyang_intern/VR_fullbody/human_models',
    gender='male',
    device=device
)

if smplx_fk.smplx_model is None:
    print("❌ SMPLX model failed to load!")
    sys.exit(1)
else:
    print("✅ SMPLX FK loaded successfully")

# 2. 创建模拟的SMPLX参数
print("\n2. Creating mock SMPLX parameters...")
batch_size = 2
smplx_params = {
    'body_pose': torch.randn(batch_size, 63, device=device),
    'global_orient': torch.randn(batch_size, 3, device=device),
    'betas': torch.randn(batch_size, 10, device=device),
}
print(f"✅ Mock SMPLX params created (batch_size={batch_size})")

# 3. SMPLX Forward Kinematics
print("\n3. Running SMPLX forward kinematics...")
try:
    joints_3d = smplx_to_joints(smplx_params, smplx_fk, extract_mo2cap2=True)
    print(f"✅ SMPLX FK successful!")
    print(f"   - Output shape: {joints_3d.shape}")  # Should be (2, 15, 3)
except Exception as e:
    print(f"❌ SMPLX FK failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. 创建GT joints
print("\n4. Creating GT 3D joints...")
gt_joints_3d = torch.randn(batch_size, 15, 3, device=device)
print(f"✅ GT joints created: {gt_joints_3d.shape}")

# 5. 计算MPJPE
print("\n5. Computing MPJPE...")
try:
    mpjpe, pa_mpjpe = compute_mpjpe(joints_3d, gt_joints_3d, align_root=False)
    print(f"✅ MPJPE computed successfully!")
    print(f"   - MPJPE: {mpjpe.item():.4f} m = {mpjpe.item() * 1000:.2f} mm")
    print(f"   - PA-MPJPE: {pa_mpjpe.item():.4f} m = {pa_mpjpe.item() * 1000:.2f} mm")
except Exception as e:
    print(f"❌ MPJPE computation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 6. 测试梯度流
print("\n6. Testing gradient flow...")
smplx_params['body_pose'].requires_grad = True
smplx_params['global_orient'].requires_grad = True
smplx_params['betas'].requires_grad = True

joints_3d = smplx_to_joints(smplx_params, smplx_fk, extract_mo2cap2=True)
mpjpe, _ = compute_mpjpe(joints_3d, gt_joints_3d, align_root=False)
loss = mpjpe * 1000.0  # Convert to mm

loss.backward()

print(f"✅ Backward pass successful!")
print(f"   - body_pose grad: {smplx_params['body_pose'].grad.norm().item():.4f}")
print(f"   - global_orient grad: {smplx_params['global_orient'].grad.norm().item():.4f}")
print(f"   - betas grad: {smplx_params['betas'].grad.norm().item():.4f}")

print("\n" + "=" * 80)
print("  ✅ All tests passed!")
print("=" * 80)
