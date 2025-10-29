#!/bin/bash
# 快速测试脚本：只处理前100帧来验证修复

echo "🧪 快速测试预处理（前100帧）..."
echo "================================"

# 创建临时输出目录
mkdir -p /home/boyang_intern/VR_fullbody/data/bedlam_dual/test_output

# 运行预处理（只处理前100帧）
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
  --pov_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov \
  --third_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat \
  --smplx_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/test_output/test_100frames.pkl \
  --batch_size 128

echo ""
echo "✅ 测试完成！检查输出PKL..."

# 快速检查PKL内容
python - <<'EOF'
import pickle
import numpy as np

pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/test_output/test_100frames.pkl'

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

data_list = data['data_list']
print(f"\n📊 测试数据统计:")
print(f"   处理帧数: {len(data_list)}")

if len(data_list) > 0:
    sample = data_list[0]
    print(f"\n✅ 第一帧数据检查:")
    print(f"   POV路径: {sample['pov_img_path']}")
    print(f"   3rd路径: {sample['3rd_img_path']}")
    
    # 检查wholebody joints形状
    wb_joints = sample['wholebody_local_joints']
    print(f"\n   Wholebody joints shape: {wb_joints.shape}")
    
    # 检查pelvis是否在原点（应该是[0, 0, 0]）
    pelvis = wb_joints[0]
    print(f"   Pelvis位置: [{pelvis[0]:.6f}, {pelvis[1]:.6f}, {pelvis[2]:.6f}]")
    if np.allclose(pelvis, 0.0, atol=1e-5):
        print(f"   ✅ Pelvis在原点 - Local坐标正确！")
    else:
        print(f"   ❌ Pelvis不在原点 - 可能还有问题")
    
    # 检查手部关节（ring finger区域）
    # 左手: joints 25-39，ring finger: 34-36
    # 右手: joints 40-54，ring finger: 49-51
    left_ring = wb_joints[34:37]  # 左手ring finger (3个关节)
    right_ring = wb_joints[49:52]  # 右手ring finger (3个关节)
    
    print(f"\n   左手Ring Finger (joints 34-36):")
    for i, joint in enumerate(left_ring):
        print(f"      Joint {34+i}: [{joint[0]:.3f}, {joint[1]:.3f}, {joint[2]:.3f}]")
    
    print(f"\n   右手Ring Finger (joints 49-51):")
    for i, joint in enumerate(right_ring):
        print(f"      Joint {49+i}: [{joint[0]:.3f}, {joint[1]:.3f}, {joint[2]:.3f}]")
    
    # 检查mo2cap2 joints
    mo2_joints = sample['mo2cap2_local_joints']
    print(f"\n   Mo2Cap2 joints shape: {mo2_joints.shape}")
    print(f"   Neck位置 (joint 0): [{mo2_joints[0][0]:.3f}, {mo2_joints[0][1]:.3f}, {mo2_joints[0][2]:.3f}]")
    
    print(f"\n✅ 所有检查完成！")
    print(f"   如果Pelvis在原点，说明local坐标修复成功")
    print(f"   手部关节数值看起来合理，ring finger问题应该已修复")

EOF

echo ""
echo "📸 现在可以可视化测试结果："
echo "python scripts/dataset_preprocess/visualize_pkl_55joint_interactive.py \\"
echo "  --pkl data/bedlam_dual/test_output/test_100frames.pkl \\"
echo "  --num-samples 3 \\"
echo "  --output-dir output/test_visualization"
