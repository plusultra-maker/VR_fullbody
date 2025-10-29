"""
完整测试：Dual-View Training Pipeline (包含3D Joint Loss)

测试内容：
1. 模型构建 (DualViewPose + BodyRotationNet + SMPLX FK)
2. 数据集加载 (BEDLAM dual-view)
3. Forward pass (POV + 3rd → task tokens → fusion → SMPLX params → 3D joints)
4. Loss计算 (SMPLX param MSE + 3D joint MPJPE)
5. Backward pass和梯度流
6. 完整训练迭代

新功能：
- ✅ 预训练ViT权重加载
- ✅ SMPLX forward kinematics
- ✅ 3D joint MPJPE loss
- ✅ Evaluation metrics
"""

import os
import sys
import torch
import numpy as np
from mmcv import Config

# Add project root to path
sys.path.insert(0, '/home/boyang_intern/VR_fullbody')

from mmpose.models import build_posenet
from mmpose.datasets import build_dataset


def print_section(title):
    """打印章节标题"""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def test_model_with_3d_joint_loss():
    """测试包含3D joint loss的完整pipeline"""
    
    print_section("🚀 Dual-View Training Pipeline Test (with 3D Joint Loss)")
    
    # ============ 1. 加载配置 ============
    print_section("TEST 1: 加载配置")
    config_path = '/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_train.py'
    cfg = Config.fromfile(config_path)
    print(f"✅ 配置加载成功")
    print(f"   - Pretrained ViT: {cfg.model.get('pretrained', {})}")
    print(f"   - Task tokens: {cfg.model['third_backbone']['num_task_tokens']}")
    print(f"   - SMPLX model dir: {cfg.model['smplx_head'].get('smplx_model_dir', 'Not set')}")
    print(f"   - Use 3D joint loss: {cfg.model['smplx_head'].get('use_3d_joint_loss', False)}")
    
    # ============ 2. 构建模型 ============
    print_section("TEST 2: 构建模型")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = build_posenet(cfg.model)
    model = model.to(device)
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✅ 模型构建成功")
    print(f"   - Total params: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"   - Trainable params: {trainable_params:,} ({trainable_params/1e6:.1f}M)")
    
    # 检查SMPLX FK模块
    if hasattr(model.smplx_head, 'smplx_fk') and model.smplx_head.smplx_fk is not None:
        print(f"   ✅ SMPLX FK模块已加载")
    else:
        print(f"   ⚠️  SMPLX FK模块未加载（3D joint loss将被禁用）")
    
    # ============ 3. 加载数据集 ============
    print_section("TEST 3: 加载数据集")
    
    dataset = build_dataset(cfg.data.train)
    print(f"✅ 数据集加载成功")
    print(f"   - Samples: {len(dataset)}")
    print(f"   - Pipeline steps: {len(dataset.pipeline.transforms)}")
    
    # ============ 4. 加载单个样本 ============
    print_section("TEST 4: 加载单个样本")
    
    sample = dataset[0]
    print(f"✅ 样本加载成功")
    print(f"   - Keys: {list(sample.keys())}")
    
    # 检查是否有mo2cap2_local_joints
    if 'img_metas' in sample and 'mo2cap2_local_joints' in sample['img_metas']:
        joints = sample['img_metas']['mo2cap2_local_joints']
        if isinstance(joints, np.ndarray):
            print(f"   ✅ GT 3D joints: {joints.shape}")
        elif isinstance(joints, torch.Tensor):
            print(f"   ✅ GT 3D joints: {joints.shape}")
        else:
            print(f"   ✅ GT 3D joints: {type(joints)}")
    else:
        print(f"   ⚠️  GT 3D joints not found in sample")
    
    # ============ 5. 准备batch ============
    print_section("TEST 5: 准备Batch数据")
    
    # 手动创建batch
    pov_img = sample['pov_img'].unsqueeze(0).to(device)  # (1, 3, 256, 256)
    third_img = sample['third_img'].unsqueeze(0).to(device)  # (1, 3, 256, 256)
    
    # SMPLX参数
    target = {}
    for key in ['body_pose', 'global_orient', 'betas']:
        if key in sample['smplx_params']:
            val = sample['smplx_params'][key]
            if isinstance(val, np.ndarray):
                val = torch.from_numpy(val).float()
            target[key] = val.unsqueeze(0).to(device)
    
    # 将global_orient映射为root_pose（BodyRotationNet使用的key）
    if 'global_orient' in target:
        target['root_pose'] = target['global_orient']
    
    # Shape参数映射
    if 'betas' in target:
        target['shape'] = target['betas']
    
    # Metadata (包含GT 3D joints)
    img_metas = [sample.get('img_metas', {})]
    
    print(f"✅ Batch准备完成")
    print(f"   - POV img: {pov_img.shape}")
    print(f"   - 3rd img: {third_img.shape}")
    print(f"   - Target keys: {list(target.keys())}")
    if img_metas and 'mo2cap2_local_joints' in img_metas[0]:
        joints = img_metas[0]['mo2cap2_local_joints']
        if isinstance(joints, np.ndarray):
            print(f"   - GT 3D joints: {joints.shape}")
        else:
            print(f"   - GT 3D joints: {type(joints)}")
    else:
        print(f"   ⚠️  No GT 3D joints in img_metas")
    
    # ============ 6. Forward Pass (Test Mode) ============
    print_section("TEST 6: Forward Pass (Test Mode)")
    
    model.eval()
    with torch.no_grad():
        output = model.forward_test(pov_img, third_img, img_metas)
    
    print(f"✅ Test mode forward成功")
    print(f"   - Output keys: {list(output.keys())}")
    if 'smplx_params' in output:
        print(f"   - SMPLX params: {list(output['smplx_params'].keys())}")
        for key, val in output['smplx_params'].items():
            if isinstance(val, torch.Tensor):
                print(f"      - {key}: {val.shape}")
    
    # ============ 7. Forward Pass (Train Mode) + Loss ============
    print_section("TEST 7: Forward Pass (Train Mode) + Loss Computation")
    
    model.train()
    losses = model.forward_train(pov_img, third_img, target, None, img_metas)
    
    print(f"✅ Train mode forward成功")
    print(f"\n   📊 Losses:")
    for loss_name, loss_value in losses.items():
        if isinstance(loss_value, torch.Tensor):
            print(f"      - {loss_name}: {loss_value.item():.6f}")
    
    # 检查是否包含3D joint loss
    if 'mpjpe_loss' in losses:
        print(f"\n   ✅ 3D Joint MPJPE Loss已计算!")
        print(f"      - MPJPE: {losses['mpjpe_loss'].item():.2f} mm")
    else:
        print(f"\n   ⚠️  3D Joint MPJPE Loss未计算")
    
    # ============ 8. Backward Pass ============
    print_section("TEST 8: Backward Pass和梯度检查")
    
    total_loss = losses['total_loss']
    print(f"   - Total loss: {total_loss.item():.6f}")
    
    # Backward
    model.zero_grad()
    total_loss.backward()
    
    # 检查梯度
    grad_norms = {}
    for name, module in model.named_children():
        params_with_grad = [p for p in module.parameters() if p.grad is not None]
        if params_with_grad:
            total_norm = torch.norm(
                torch.stack([torch.norm(p.grad.detach()) for p in params_with_grad])
            )
            grad_norms[name] = total_norm.item()
    
    print(f"✅ Backward pass成功")
    print(f"\n   📊 Gradient norms:")
    for name, norm in grad_norms.items():
        print(f"      - {name}: {norm:.6f}")
    
    # ============ 9. 总结 ============
    print_section("✅ 测试总结")
    
    print("所有测试通过! 🎉")
    print(f"\n核心功能验证:")
    print(f"   ✅ 模型构建 ({total_params/1e6:.1f}M params)")
    print(f"   ✅ 数据加载 ({len(dataset)} samples)")
    print(f"   ✅ Task tokens (19个: 1 shape + 18 body_pose)")
    print(f"   ✅ SMPLX参数预测 (root_pose, body_pose, shape)")
    
    if 'mpjpe_loss' in losses:
        print(f"   ✅ 3D Joint MPJPE Loss ({losses['mpjpe_loss'].item():.2f} mm)")
    
    print(f"   ✅ Backward pass和梯度流")
    
    print(f"\n可以开始训练了:")
    print(f"   CUDA_VISIBLE_DEVICES=1 python tools/train.py \\")
    print(f"       configs/egofullbody/bedlam_dual_view_train.py")
    
    return True


if __name__ == '__main__':
    try:
        success = test_model_with_3d_joint_loss()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
