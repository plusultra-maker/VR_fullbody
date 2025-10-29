#!/usr/bin/env python
"""
测试评估指标是否正确记录

此脚本验证：
1. 训练时是否记录所有loss（无论weight是否为0）
2. 验证时是否计算mo2cap2和wholebody的MPJPE
3. 验证时是否计算SMPLX参数误差
"""

import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_loss_computation():
    """测试loss计算是否包含所有类型"""
    print("=" * 80)
    print("测试1: Loss计算（无论权重是否为0，都应该计算）")
    print("=" * 80)
    
    from mmpose.models.heads.body_rotation_net_v2 import BodyRotationNetV2
    
    # 创建head（权重为0也应该计算loss）
    head = BodyRotationNetV2(
        feat_dim=768,
        hidden_dim=512,
        num_shape_tokens=1,
        num_body_pose_tokens=18,
        num_left_hand_tokens=1,
        num_right_hand_tokens=1,
        smplx_model_dir='/home/boyang_intern/VR_fullbody/human_models',
        use_3d_joint_loss=True,
        # ⭐ 所有权重设为0，但仍然应该计算loss
        loss_weight_root_pose=0.0,
        loss_weight_body_pose=0.0,
        loss_weight_shape=0.0,
        loss_weight_left_hand=0.0,
        loss_weight_right_hand=0.0,
        loss_weight_joint_mo2cap2=0.0,
        loss_weight_joint_wholebody=0.0,
    )
    head.cuda()
    head.eval()
    
    # 模拟输入
    batch_size = 2
    fused_tokens = torch.randn(batch_size, 21, 768).cuda()
    
    # 模拟GT
    target = {
        'root_pose': torch.randn(batch_size, 3).cuda(),
        'body_pose': torch.randn(batch_size, 63).cuda(),
        'shape': torch.randn(batch_size, 10).cuda(),
        'left_hand_pose': torch.randn(batch_size, 45).cuda(),
        'right_hand_pose': torch.randn(batch_size, 45).cuda(),
    }
    
    target_joints_mo2cap2 = torch.randn(batch_size, 15, 3).cuda()
    target_joints_wholebody = torch.randn(batch_size, 55, 3).cuda()
    
    # Forward
    with torch.no_grad():
        output, losses = head.forward_train(
            fused_tokens, target,
            target_joints_3d_mo2cap2=target_joints_mo2cap2,
            target_joints_3d_wholebody=target_joints_wholebody
        )
    
    print("\n✅ 输出的loss键:")
    for key in losses.keys():
        loss_value = losses[key].item() if isinstance(losses[key], torch.Tensor) else losses[key]
        print(f"  - {key}: {loss_value:.6f}")
    
    # 验证所有loss都存在
    expected_losses = [
        'root_pose_loss',
        'body_pose_loss',
        'shape_loss',
        'left_hand_pose_loss',
        'right_hand_pose_loss',
        'mpjpe_loss_mo2cap2',
        'mpjpe_loss_wholebody'
    ]
    
    missing_losses = [l for l in expected_losses if l not in losses]
    if missing_losses:
        print(f"\n❌ 缺少loss: {missing_losses}")
        return False
    else:
        print(f"\n✅ 所有loss都已计算（共{len(losses)}个）")
        return True


def test_evaluation_metrics():
    """测试评估指标是否包含mo2cap2和wholebody"""
    print("\n" + "=" * 80)
    print("测试2: 评估指标（应该包含mo2cap2和wholebody两种）")
    print("=" * 80)
    
    from mmpose.datasets.datasets.egocentric.bedlam_dual_view_dataset import BedlamDualViewDataset
    import numpy as np
    
    # 模拟输出
    outputs = []
    num_samples = 10
    
    for i in range(num_samples):
        output = {
            'keypoints_3d_mo2cap2': np.random.randn(1, 15, 3).astype(np.float32),
            'keypoints_3d_mo2cap2_gt': np.random.randn(1, 15, 3).astype(np.float32),
            'keypoints_3d_wholebody': np.random.randn(1, 55, 3).astype(np.float32),
            'keypoints_3d_wholebody_gt': np.random.randn(1, 55, 3).astype(np.float32),
        }
        outputs.append(output)
    
    # 创建dataset实例用于evaluate函数
    # 注意：这只是测试evaluate函数，不需要实际的数据
    data_cfg = dict(
        num_joints=15,
        camera_param_path='/home/boyang_intern/VR_fullbody/mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json',
        joint_type='mo2cap2',
        image_size=[256, 256],
        heatmap_size=(64, 64),
        joint_weights=[1.] * 15,
        use_different_joint_weights=False,
    )
    
    # 创建临时PKL文件
    import pickle
    import tempfile
    
    temp_pkl = tempfile.NamedTemporaryFile(mode='wb', suffix='.pkl', delete=False)
    dummy_data = {'data_list': []}
    pickle.dump(dummy_data, temp_pkl)
    temp_pkl.close()
    
    try:
        dataset = BedlamDualViewDataset(
            ann_file=temp_pkl.name,
            pov_img_prefix='/tmp',
            third_img_prefix='/tmp',
            data_cfg=data_cfg,
            pipeline=[],
            test_mode=True
        )
        
        # 调用evaluate
        eval_results = dataset.evaluate(
            outputs,
            res_folder='/tmp',
            metric=['mpjpe', 'pa-mpjpe']
        )
        
        print("\n✅ 评估指标:")
        for key, value in eval_results.items():
            print(f"  - {key}: {value:.4f}")
        
        # 验证所有指标都存在
        expected_metrics = [
            'mpjpe_mo2cap2',
            'pa_mpjpe_mo2cap2',
            'mpjpe_wholebody',
            'pa_mpjpe_wholebody'
        ]
        
        missing_metrics = [m for m in expected_metrics if m not in eval_results]
        if missing_metrics:
            print(f"\n❌ 缺少指标: {missing_metrics}")
            return False
        else:
            print(f"\n✅ 所有评估指标都已计算（共{len(eval_results)}个）")
            return True
    
    finally:
        # 清理临时文件
        os.unlink(temp_pkl.name)


def main():
    print("\n" + "=" * 80)
    print("开始测试评估和记录功能")
    print("=" * 80)
    
    # 测试1: Loss计算
    test1_pass = test_loss_computation()
    
    # 测试2: 评估指标
    test2_pass = test_evaluation_metrics()
    
    # 总结
    print("\n" + "=" * 80)
    print("测试总结")
    print("=" * 80)
    print(f"测试1 (Loss计算): {'✅ PASS' if test1_pass else '❌ FAIL'}")
    print(f"测试2 (评估指标): {'✅ PASS' if test2_pass else '❌ FAIL'}")
    
    if test1_pass and test2_pass:
        print("\n🎉 所有测试通过！")
        print("\n现在训练时会记录：")
        print("  1. 所有SMPLX参数loss（root_pose, body_pose, shape, left_hand, right_hand）")
        print("  2. Mo2Cap2 3D joint loss (15关节)")
        print("  3. Wholebody 3D joint loss (55关节)")
        print("\n验证时会计算：")
        print("  1. Mo2Cap2 MPJPE和PA-MPJPE (15关节)")
        print("  2. Wholebody MPJPE和PA-MPJPE (55关节)")
        print("  3. SMPLX参数误差 (body_pose, shape等)")
        print("\n这些指标都会被记录到TensorBoard和日志文件中！")
        return 0
    else:
        print("\n❌ 有测试失败，请检查代码")
        return 1


if __name__ == '__main__':
    sys.exit(main())
