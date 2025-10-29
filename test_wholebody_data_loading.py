"""
验证 wholebody_local_joints 是否被正确加载到 img_metas
"""
import sys
import numpy as np
from mmcv import Config

# 加载配置
config_file = 'configs/egofullbody/bedlam_dual_view_train_debug.py'
cfg = Config.fromfile(config_file)

# 构建dataset
from mmpose.datasets import build_dataset
dataset = build_dataset(cfg.data.train)

print("=" * 80)
print("Testing dataset sample...")
print("=" * 80)

# 获取第一个样本（未经过pipeline）
sample_raw = dataset.prepare_data(0)
print(f"\n✅ prepare_data() output keys: {list(sample_raw.keys())}")

if 'mo2cap2_local_joints' in sample_raw:
    print(f"✅ mo2cap2_local_joints shape: {sample_raw['mo2cap2_local_joints'].shape}")
else:
    print(f"❌ mo2cap2_local_joints NOT FOUND")

if 'wholebody_local_joints' in sample_raw:
    print(f"✅ wholebody_local_joints shape: {sample_raw['wholebody_local_joints'].shape}")
else:
    print(f"❌ wholebody_local_joints NOT FOUND")

print("\n" + "=" * 80)
print("Testing after pipeline...")
print("=" * 80)

# 获取第一个样本（经过pipeline）
sample = dataset[0]
print(f"\nSample keys after pipeline: {list(sample.keys())}")

if 'img_metas' in sample:
    img_metas = sample['img_metas'].data
    print(f"\nimg_metas type: {type(img_metas)}")
    print(f"img_metas keys: {list(img_metas.keys())}")
    
    if 'mo2cap2_local_joints' in img_metas:
        print(f"✅ mo2cap2_local_joints in img_metas: shape={img_metas['mo2cap2_local_joints'].shape}")
    else:
        print(f"❌ mo2cap2_local_joints NOT in img_metas")
    
    if 'wholebody_local_joints' in img_metas:
        print(f"✅ wholebody_local_joints in img_metas: shape={img_metas['wholebody_local_joints'].shape}")
    else:
        print(f"❌ wholebody_local_joints NOT in img_metas")
else:
    print(f"❌ img_metas NOT in sample")

print("\n" + "=" * 80)
print("Test complete!")
print("=" * 80)
