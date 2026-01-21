#!/bin/bash

# 测试SMPLX不同性别对FK结果的影响

source ~/miniconda3/bin/activate VR_egowholemocap

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/test_gender_fk_difference.py \
  --smplx_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --output_dir /home/boyang_intern/VR_fullbody/data/gender_fk_test \
  --num_samples 50 \
  --random_seed 42 \
  --device cuda

echo "Gender FK test complete!"
echo "Results: /home/boyang_intern/VR_fullbody/data/gender_fk_test/"
