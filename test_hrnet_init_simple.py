#!/usr/bin/env python3
"""
简单测试HRNet手部检测器初始化

用法:
    python test_hrnet_init_simple.py
"""

import os
import sys
from pathlib import Path

print("=" * 80)
print("🧪 测试HRNet手部检测器初始化")
print("=" * 80)

# 检查包安装
print("\n📦 检查依赖包...")
try:
    import mmpose
    print(f"✅ mmpose: {mmpose.__version__}")
    mmpose_root = os.path.dirname(os.path.dirname(mmpose.__file__))
    print(f"   安装路径: {mmpose_root}")
except ImportError as e:
    print(f"❌ mmpose 未安装: {e}")
    sys.exit(1)

try:
    import mmdet
    print(f"✅ mmdet: {mmdet.__version__}")
    mmdet_root = os.path.dirname(os.path.dirname(mmdet.__file__))
    print(f"   安装路径: {mmdet_root}")
except ImportError as e:
    print(f"❌ mmdet 未安装: {e}")
    sys.exit(1)

# 检查配置文件
print("\n🔍 检查配置文件...")

pose_config_paths = [
    'configs/hand_2d_keypoint/topdown_heatmap/hand5/td-hm_hrnet-w32_8xb64-210e_hand-256x256.py',
    os.path.join(mmpose_root, 'configs/hand_2d_keypoint/topdown_heatmap/hand5/td-hm_hrnet-w32_8xb64-210e_hand-256x256.py'),
    os.path.join(mmpose_root, 'mmpose', '.mim', 'configs/hand_2d_keypoint/topdown_heatmap/hand5/td-hm_hrnet-w32_8xb64-210e_hand-256x256.py'),
]

pose_config = None
for path in pose_config_paths:
    if os.path.exists(path):
        pose_config = path
        print(f"✅ 找到HRNet配置: {path}")
        break

if pose_config is None:
    print(f"❌ 未找到HRNet配置文件，尝试的路径:")
    for path in pose_config_paths:
        print(f"   - {path}")
    print("\n建议:")
    print("   1. 克隆mmpose 0.29源代码:")
    print("      git clone https://github.com/open-mmlab/mmpose.git -b v0.29.0")
    print("   2. 在mmpose根目录运行此脚本")
else:
    # 测试初始化
    print("\n🚀 测试初始化检测器...")
    
    try:
        from mmpose.apis import init_pose_model
        
        pose_checkpoint = 'https://download.openmmlab.com/mmpose/top_down/hrnet/hand5/hrnet_w32_hand5_8xb64-210e_hand-256x256-8d5b6b04_20230126.pth'
        
        print(f"   配置: {pose_config}")
        print(f"   权重: {pose_checkpoint}")
        print(f"   正在下载和初始化...")
        
        pose_model = init_pose_model(pose_config, pose_checkpoint, device='cpu')
        
        print(f"✅ HRNet姿态模型初始化成功！")
        print(f"   模型类型: {type(pose_model)}")
        
    except Exception as e:
        import traceback
        print(f"❌ 初始化失败:")
        traceback.print_exc()

print("\n" + "=" * 80)
