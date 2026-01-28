#!/usr/bin/env python
"""
测试equidistant hand crop修复是否正确
"""

import os
import sys
sys.path.append('/home/boyang_intern/VR_fullbody')

import numpy as np
import cv2
import pickle
from mmpose.datasets.pipelines.hand_transforms import CropHandImagesEquidistant

def test_equidistant_crop():
    print("🧪 测试Equidistant Crop修复...")
    
    # 加载一些测试数据
    pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train_debug.pkl'
    
    if not os.path.exists(pkl_path):
        print(f"❌ 找不到PKL文件: {pkl_path}")
        return False
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✅ 加载了 {len(data)} 个样本")
    
    # 创建CropHandImagesEquidistant transform
    equid_cfg = {
        'focal_length': 326.0,
        'cx': 512.0, 
        'cy': 512.0
    }
    
    crop_transform = CropHandImagesEquidistant(
        hand_img_size=128,
        equid_cfg=equid_cfg
    )
    
    # 测试几个样本
    success_count = 0
    test_count = 5
    
    for i in range(min(test_count, len(data))):
        sample = data[i]
        
        # 检查是否有有效的equidistant bbox
        for hand_type in ['left_hand', 'right_hand']:
            equid_key = f'{hand_type}_bbox_equidistant'
            
            if equid_key in sample and sample[equid_key] is not None:
                bbox_equid = np.array(sample[equid_key])
                
                if len(bbox_equid) >= 6:
                    print(f"\n📋 Sample {i}, {hand_type}:")
                    print(f"  bbox_equid: {bbox_equid}")
                    
                    # 创建一个假的测试图像
                    test_img = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
                    
                    # 测试crop
                    try:
                        cropped = crop_transform._crop_hand_equidistant(
                            test_img, bbox_equid
                        )
                        
                        if cropped is not None and cropped.shape == (128, 128, 3):
                            print(f"  ✅ Crop成功: {cropped.shape}")
                            success_count += 1
                        else:
                            print(f"  ❌ Crop失败: shape={cropped.shape if cropped is not None else 'None'}")
                            
                    except Exception as e:
                        print(f"  ❌ Crop异常: {e}")
                        import traceback
                        traceback.print_exc()
                    
                    # 只测试每个样本的第一个有效手部
                    break
    
    print(f"\n🎯 测试结果: {success_count}/{test_count} 成功")
    
    if success_count == test_count:
        print("✅ 所有测试通过！Equidistant crop修复成功。")
        return True
    else:
        print("❌ 部分测试失败，需要进一步检查。")
        return False

if __name__ == '__main__':
    success = test_equidistant_crop()
    sys.exit(0 if success else 1)