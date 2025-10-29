"""最简单的SMPLX测试"""
import sys
sys.path.insert(0, '.')
import torch
from mmpose.utils.smplx_utils import SMPLXForwardKinematics

print("=" * 60)
print("Testing SMPLX FK (Simple)")
print("=" * 60)

device = 'cuda:0'

# 1. 加载SMPLX模型
print("\n1. Loading SMPLX model...")
smplx_fk = SMPLXForwardKinematics(
    smplx_model_dir='/home/boyang_intern/VR_fullbody/human_models',
    gender='male',
    device=device
)

if smplx_fk.smplx_model is None:
    print("❌ Failed to load SMPLX model!")
    sys.exit(1)

print("✅ SMPLX model loaded")

# 2. 测试前向传播
print("\n2. Testing forward pass...")
batch_size = 2
body_pose = torch.randn(batch_size, 63, device=device)
global_orient = torch.randn(batch_size, 3, device=device)
betas = torch.randn(batch_size, 10, device=device)

try:
    joints_127 = smplx_fk(body_pose, global_orient, betas)
    print(f"✅ Forward pass successful")
    print(f"   Output shape: {joints_127.shape}")  # Should be (2, 127, 3)
except Exception as e:
    print(f"❌ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. 提取Mo2Cap2关节
print("\n3. Extracting Mo2Cap2 joints...")
mo2cap2_joints = smplx_fk.extract_mo2cap2_joints(joints_127)
print(f"✅ Mo2Cap2 joints extracted")
print(f"   Shape: {mo2cap2_joints.shape}")  # Should be (2, 15, 3)

print("\n" + "=" * 60)
print("✅ All tests passed!")
print("=" * 60)
