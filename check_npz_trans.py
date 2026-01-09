import numpy as np
import os

output_dir = "./visualizations/val_predictions/motion_npz"
seq_name = "seq_001972"

pred_path = os.path.join(output_dir, f"{seq_name}_pred.npz")
gt_path = os.path.join(output_dir, f"{seq_name}_gt.npz")

if os.path.exists(pred_path):
    data = np.load(pred_path)
    if 'trans' in data:
        print(f"Pred trans shape: {data['trans'].shape}")
        print(f"Pred trans sample (first 3): \n{data['trans'][:3]}")
    else:
        print("Pred trans not found")

if os.path.exists(gt_path):
    data = np.load(gt_path)
    if 'trans' in data:
        print(f"GT trans shape: {data['trans'].shape}")
        print(f"GT trans sample (first 3): \n{data['trans'][:3]}")
    else:
        print("GT trans not found")
