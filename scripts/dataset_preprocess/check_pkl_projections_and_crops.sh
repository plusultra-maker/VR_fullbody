source ~/miniconda3/bin/activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=0

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/check_pkl_projections_and_crops.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_dual_2D_visib_1210.pkl \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_check_1210 \
  --num_samples 100