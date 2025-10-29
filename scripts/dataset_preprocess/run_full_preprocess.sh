#!/bin/bash
# 完整预处理脚本：生成bedlam_dual_full.pkl（所有31,291帧）

echo "🚀 开始完整预处理..."
echo "================================"
echo "✅ 已修复问题："
echo "   1. Local坐标：Pelvis现在在原点[0,0,0]"
echo "   2. 手部姿势：使用正确的索引[75:120]和[120:165]"
echo "   3. Ring finger：修复了PCA系数错位问题"
echo "   4. 面部姿势：添加了jaw/eye参数支持"
echo ""
echo "📊 数据规模："
echo "   总帧数: 31,291"
echo "   批量大小: 512（GPU加速bbox检测）"
echo "   预计时间: 30-60分钟"
echo ""

# 运行完整预处理
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
  --pov_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov \
  --third_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat \
  --smplx_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_full.pkl \
  --batch_size 512 \
  --resume

echo ""
echo "✅ 预处理完成！"
echo ""
echo "📸 下一步：可视化验证"
echo "运行以下命令检查生成的数据："
echo ""
echo "python scripts/dataset_preprocess/visualize_pkl_55joint_interactive.py \\"
echo "  --pkl data/bedlam_dual/annotations/bedlam_dual_full.pkl \\"
echo "  --num-samples 3 \\"
echo "  --output-dir output/visualization_dual_full"
