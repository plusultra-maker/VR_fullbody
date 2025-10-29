#!/usr/bin/env python3
"""
测试BedlamDualViewDataset是否能正常加载数据
"""

import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from mmpose.datasets.datasets.egocentric.bedlam_dual_view_dataset import BedlamDualViewDataset


def test_dataset_loading():
    """测试数据集加载"""
    
    print("=" * 80)
    print("🧪 测试 BedlamDualViewDataset")
    print("=" * 80)
    
    # 配置
    ann_file = 'data/bedlam_dual/annotations/train.pkl'
    pov_img_prefix = 'data/bedlam_dual/images_pov'
    third_img_prefix = 'data/bedlam_dual/images_3rd'
    
    data_cfg = dict(
        image_size=[256, 256],
        num_output_channels=15,
        num_joints=15,
        joint_type='mo2cap2',  # 使用15个身体关节
        camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json',
    )
    
    # 简单pipeline（不做变换）
    pipeline = []
    
    # 创建数据集
    print(f"\n📦 创建数据集实例...")
    try:
        dataset = BedlamDualViewDataset(
            ann_file=ann_file,
            pov_img_prefix=pov_img_prefix,
            third_img_prefix=third_img_prefix,
            data_cfg=data_cfg,
            pipeline=pipeline,
            test_mode=False
        )
        print(f"   ✅ 数据集创建成功")
    except Exception as e:
        print(f"   ❌ 数据集创建失败: {e}")
        return False
    
    # 检查数据集大小
    print(f"\n📊 数据集信息:")
    print(f"   样本数: {len(dataset)}")
    
    # 测试读取第一个样本
    print(f"\n🔍 读取第一个样本...")
    try:
        sample = dataset.prepare_data(0)
        print(f"   ✅ 样本读取成功")
        
        print(f"\n📋 样本内容:")
        print(f"   POV图片: {sample['pov_image_file']}")
        print(f"   3rd图片: {sample['third_image_file']}")
        print(f"   包含SMPLX参数: {sample['has_smplx']}")
        
        if sample['has_smplx']:
            smplx_params = sample['smplx_params']
            print(f"\n   SMPLX参数:")
            for key, val in smplx_params.items():
                if hasattr(val, 'shape'):
                    print(f"      {key}: shape={val.shape}, dtype={val.dtype}")
                else:
                    print(f"      {key}: {val}")
        
        print(f"\n   3D关节: shape={sample['keypoints_3d'].shape}")
        print(f"   可见性: shape={sample['keypoints_3d_visible'].shape}")
        
        # 检查文件是否存在
        import os
        pov_exists = os.path.exists(sample['pov_image_file'])
        third_exists = os.path.exists(sample['third_image_file'])
        print(f"\n   POV图片存在: {pov_exists}")
        print(f"   3rd图片存在: {third_exists}")
        
        if not pov_exists or not third_exists:
            print(f"   ⚠️  警告: 图片文件不存在!")
        
    except Exception as e:
        print(f"   ❌ 样本读取失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print(f"\n" + "=" * 80)
    print("✅ 测试通过!")
    print("=" * 80)
    
    return True


if __name__ == '__main__':
    success = test_dataset_loading()
    sys.exit(0 if success else 1)
