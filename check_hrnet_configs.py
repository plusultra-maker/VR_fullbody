#!/usr/bin/env python3
"""
检查HRNet手部检测所需的配置文件是否存在

用法:
    python check_hrnet_configs.py
"""

import os
from pathlib import Path

print("=" * 80)
print("🔍 检查HRNet配置文件")
print("=" * 80)

# 需要的配置文件
configs = [
    {
        'name': 'Faster R-CNN 检测器配置',
        'path': 'demo/mmdetection_cfg/faster_rcnn_r50_fpn_coco.py',
        'description': '用于检测手部区域的Faster R-CNN配置'
    },
    {
        'name': 'HRNet姿态估计配置',
        'path': 'configs/hand_2d_keypoint/topdown_heatmap/hand5/td-hm_hrnet-w32_8xb64-210e_hand-256x256.py',
        'description': '用于手部姿态估计的HRNet配置'
    }
]

print("\n检查结果:")
print("-" * 80)

all_exist = True
for config in configs:
    full_path = Path(config['path'])
    exists = full_path.exists()
    
    status = "✅" if exists else "❌"
    print(f"\n{status} {config['name']}")
    print(f"   路径: {config['path']}")
    print(f"   描述: {config['description']}")
    print(f"   状态: {'存在' if exists else '不存在'}")
    
    if exists:
        print(f"   大小: {full_path.stat().st_size} bytes")
    
    if not exists:
        all_exist = False

print("\n" + "=" * 80)

if all_exist:
    print("✅ 所有配置文件都存在！可以开始测试HRNet手部检测。")
else:
    print("❌ 部分配置文件缺失！")
    print("\n可能的解决方案:")
    print("1. 确保在mmpose代码库根目录运行脚本")
    print("2. 克隆mmpose 0.29版本:")
    print("   git clone https://github.com/open-mmlab/mmpose.git -b v0.29.0")
    print("3. 或使用绝对路径指定配置文件位置")

print("=" * 80)

# 检查mmpose和mmdet安装
print("\n🔍 检查Python包安装:")
print("-" * 80)

try:
    import mmpose
    print(f"✅ mmpose: {mmpose.__version__}")
except ImportError:
    print("❌ mmpose 未安装")

try:
    import mmdet
    print(f"✅ mmdet: {mmdet.__version__}")
except ImportError:
    print("❌ mmdet 未安装")

try:
    import mmcv
    print(f"✅ mmcv: {mmcv.__version__}")
except ImportError:
    print("❌ mmcv 未安装")

print("=" * 80)
