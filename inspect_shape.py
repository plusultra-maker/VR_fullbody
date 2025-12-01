import pickle
import sys
import numpy as np

def inspect_body_shape(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, list) and len(data) > 0:
        sample = data[0]
        if 'pred_joints_body' in sample:
            print(f"Body shape: {sample['pred_joints_body'].shape}")
        if 'pred_joints_left_hand' in sample:
            print(f"Left Hand shape: {sample['pred_joints_left_hand'].shape}")

if __name__ == "__main__":
    inspect_body_shape(sys.argv[1])
