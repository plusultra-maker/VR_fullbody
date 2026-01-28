#!/bin/bash
# 直接按序列分割dual view数据集（不依赖baseline）
# 保证序列完整性：同一序列的所有帧在同一个集合（train或val）中

#python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
#  --input_pkls \
#    /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_0112.pkl \
#  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_cropped_0112/ \
#  --train_ratio 0.9 \
#  --seed 42 \
#  --filter_clean

# example of two dataset pkls
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
  --input_pkls \
    /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_equidistant_0123.pkl \
    /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_cropped_equidistant_0123.pkl \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/ \
  --train_ratio 0.9 \
  --seed 42 \
  --filter_clean