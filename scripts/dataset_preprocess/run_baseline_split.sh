python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/split_bedlam_dataset.py \
  --input_pkl /home/boyang_intern/VR_fullbody/data/my_bedlam_ego/annotations/bedlam_ego_highbmi_part1.pkl \
  --output_dir /home/boyang_intern/VR_fullbody/data/my_bedlam_ego/annotations \
  --train_ratio 0.9 \
  --seed 42 \
  --split_by_sequence