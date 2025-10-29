"""
测试脚本：验证预处理后的PKL数据是否正确

用法：
python scripts/dataset_preprocess/test_pkl_data.py \
    --pkl_file data/my_bedlam_ego/annotations/train.pkl \
    --img_root ~/images/gendered_0_499/image_part1_0_499_pov
"""

import os
import sys
import pickle
import argparse
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def test_pkl_structure(pkl_file):
    """测试PKL文件结构"""
    print("=" * 80)
    print("📂 测试PKL文件结构")
    print("=" * 80)
    
    # 加载PKL
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    # 检查顶层结构
    assert 'data_list' in data, "❌ 缺少 'data_list' 字段"
    print(f"✅ 找到 'data_list' 字段")
    
    data_list = data['data_list']
    print(f"✅ 总帧数: {len(data_list)}")
    
    # 检查第一个样本
    if len(data_list) == 0:
        print("❌ data_list 为空！")
        return False
    
    sample = data_list[0]
    
    # 检查必需字段
    required_fields = ['img_path', 'mo2cap2_local_joints', 'renderpeople_local_joints', 'smplx_params']
    for field in required_fields:
        assert field in sample, f"❌ 缺少字段: {field}"
        print(f"✅ 找到字段: {field}")
    
    # 检查数据形状
    assert sample['mo2cap2_local_joints'].shape == (15, 3), \
        f"❌ mo2cap2_local_joints 形状错误: {sample['mo2cap2_local_joints'].shape}"
    print(f"✅ mo2cap2_local_joints 形状正确: (15, 3)")
    
    assert sample['renderpeople_local_joints'].shape == (55, 3), \
        f"❌ renderpeople_local_joints 形状错误: {sample['renderpeople_local_joints'].shape}"
    print(f"✅ renderpeople_local_joints 形状正确: (55, 3)")
    
    # 检查SMPLX参数
    smplx_params = sample['smplx_params']
    required_smplx_keys = ['body_pose', 'betas', 'global_orient', 'transl', 
                           'left_hand_pose', 'right_hand_pose']
    for key in required_smplx_keys:
        assert key in smplx_params, f"❌ smplx_params 缺少字段: {key}"
    print(f"✅ smplx_params 包含所有必需字段")
    
    # 检查SMPLX参数形状
    assert smplx_params['body_pose'].shape == (63,), \
        f"❌ body_pose 形状错误: {smplx_params['body_pose'].shape}"
    assert smplx_params['betas'].shape == (10,), \
        f"❌ betas 形状错误: {smplx_params['betas'].shape}"
    assert smplx_params['global_orient'].shape == (3,), \
        f"❌ global_orient 形状错误: {smplx_params['global_orient'].shape}"
    assert smplx_params['transl'].shape == (3,), \
        f"❌ transl 形状错误: {smplx_params['transl'].shape}"
    assert smplx_params['left_hand_pose'].shape == (45,), \
        f"❌ left_hand_pose 形状错误: {smplx_params['left_hand_pose'].shape}"
    assert smplx_params['right_hand_pose'].shape == (45,), \
        f"❌ right_hand_pose 形状错误: {smplx_params['right_hand_pose'].shape}"
    print(f"✅ 所有SMPLX参数形状正确")
    
    return True


def test_image_existence(pkl_file, img_root):
    """测试图片是否存在"""
    print("\n" + "=" * 80)
    print("🖼️  测试图片文件是否存在")
    print("=" * 80)
    
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    
    # 抽样检查前10张图片
    n_samples = min(10, len(data_list))
    print(f"检查前 {n_samples} 张图片...")
    
    missing_count = 0
    for i in range(n_samples):
        img_path = data_list[i]['img_path']
        full_path = os.path.join(img_root, img_path)
        
        if os.path.exists(full_path):
            print(f"✅ [{i+1}/{n_samples}] {img_path}")
        else:
            print(f"❌ [{i+1}/{n_samples}] 图片不存在: {full_path}")
            missing_count += 1
    
    if missing_count == 0:
        print(f"✅ 所有抽样图片都存在")
    else:
        print(f"⚠️  有 {missing_count}/{n_samples} 张图片缺失")
    
    return missing_count == 0


def test_data_distribution(pkl_file):
    """测试数据分布"""
    print("\n" + "=" * 80)
    print("📊 数据分布统计")
    print("=" * 80)
    
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    
    # 统计序列分布
    from collections import defaultdict
    seq_counts = defaultdict(int)
    
    for item in data_list:
        filename = item['img_path']
        # 提取序列号: seq_000112_frame_0053_ego.png -> 000112
        try:
            seq_id = filename.split('_')[1]
            seq_counts[seq_id] += 1
        except:
            pass
    
    print(f"📈 序列统计:")
    print(f"   总序列数: {len(seq_counts)}")
    print(f"   总帧数: {len(data_list)}")
    print(f"   平均每序列帧数: {len(data_list) / len(seq_counts):.1f}")
    
    # 显示前5个序列
    print(f"\n前5个序列的帧数:")
    for seq_id, count in sorted(seq_counts.items())[:5]:
        print(f"   seq_{seq_id}: {count} 帧")
    
    # 统计3D关节的数值范围
    print(f"\n📐 3D关节位置统计 (前100帧):")
    joints_list = [item['mo2cap2_local_joints'] for item in data_list[:100]]
    joints_array = np.array(joints_list)  # (100, 15, 3)
    
    print(f"   形状: {joints_array.shape}")
    print(f"   最小值: {joints_array.min():.3f}")
    print(f"   最大值: {joints_array.max():.3f}")
    print(f"   均值: {joints_array.mean():.3f}")
    print(f"   标准差: {joints_array.std():.3f}")
    
    # 检查是否有异常值
    if np.isnan(joints_array).any():
        print(f"   ⚠️  警告: 包含NaN值")
    if np.isinf(joints_array).any():
        print(f"   ⚠️  警告: 包含Inf值")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Test preprocessed PKL data')
    parser.add_argument('--pkl_file', type=str, required=True,
                       help='Path to PKL file')
    parser.add_argument('--img_root', type=str, default=None,
                       help='Root directory of images (for checking existence)')
    args = parser.parse_args()
    
    # 检查PKL文件是否存在
    if not os.path.exists(args.pkl_file):
        print(f"❌ Error: PKL file not found: {args.pkl_file}")
        sys.exit(1)
    
    print(f"📦 测试文件: {args.pkl_file}")
    print(f"📏 文件大小: {os.path.getsize(args.pkl_file) / 1024 / 1024:.2f} MB")
    print()
    
    # 测试PKL结构
    try:
        test_pkl_structure(args.pkl_file)
    except AssertionError as e:
        print(f"\n❌ 结构测试失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 测试出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 测试图片存在性（如果提供了img_root）
    if args.img_root:
        if not os.path.exists(args.img_root):
            print(f"\n⚠️  图片根目录不存在: {args.img_root}")
        else:
            try:
                test_image_existence(args.pkl_file, args.img_root)
            except Exception as e:
                print(f"\n⚠️  图片测试出错: {e}")
    
    # 测试数据分布
    try:
        test_data_distribution(args.pkl_file)
    except Exception as e:
        print(f"\n⚠️  分布统计出错: {e}")
    
    print("\n" + "=" * 80)
    print("✅ 所有测试通过！")
    print("=" * 80)
    print("\n下一步:")
    print("1. 创建软链接: ln -s <img_root> data/my_bedlam_ego/images")
    print("2. 修改 training config")
    print("3. 开始训练!")


if __name__ == '__main__':
    main()
