#!/usr/bin/env python3
"""
Visualize 2D Joint Projections from PKL
"""

import os
import sys
import cv2
import pickle
import random
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

def visualize_2d_joints(img, joints_2d, color=(0, 0, 255), radius=3):
    """Draw 2D joints on image."""
    vis_img = img.copy()
    if joints_2d is None:
        return vis_img
        
    for pt in joints_2d:
        if pt[0] >= 0 and pt[1] >= 0:
            cv2.circle(vis_img, (int(pt[0]), int(pt[1])), radius, color, -1)
            
    return vis_img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', type=str, required=True, help='Path to dataset PKL')
    parser.add_argument('--pov_img_dir', type=str, required=True)
    parser.add_argument('--third_img_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='vis_pkl_2d_joints')
    parser.add_argument('--num_samples', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    print(f"Total samples: {len(data_list)}")
    
    # Select Samples
    indices = random.sample(range(len(data_list)), min(args.num_samples, len(data_list)))
    
    for idx in tqdm(indices, desc="Visualizing"):
        sample = data_list[idx]
        
        # Load Images
        pov_path = os.path.join(args.pov_img_dir, sample['pov_img_path'])
        third_path = os.path.join(args.third_img_dir, sample['3rd_img_path'])
        
        if not os.path.exists(pov_path):
            print(f"Missing POV image: {pov_path}")
            continue
        if not os.path.exists(third_path):
            print(f"Missing 3rd image: {third_path}")
            continue
            
        pov_img = cv2.imread(pov_path)
        third_img = cv2.imread(third_path)
        
        # Get Joints
        joints_2d_ego = sample.get('joints_2d_ego')
        joints_2d_3rd = sample.get('joints_2d_3rd')
        
        # Visualize Ego
        if joints_2d_ego is not None:
            vis_ego = visualize_2d_joints(pov_img, joints_2d_ego, color=(0, 255, 255)) # Yellow
            
            # Draw Hand BBoxes if available
            if sample.get('bbox_ego_left_hand') is not None:
                x, y, w, h = sample['bbox_ego_left_hand'].astype(int)
                cv2.rectangle(vis_ego, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if sample.get('bbox_ego_right_hand') is not None:
                x, y, w, h = sample['bbox_ego_right_hand'].astype(int)
                cv2.rectangle(vis_ego, (x, y), (x+w, y+h), (0, 0, 255), 2)
                
            cv2.imwrite(os.path.join(args.output_dir, f"sample_{idx}_ego.jpg"), vis_ego)
        else:
            print(f"Sample {idx}: No Ego 2D joints")
            
        # Visualize 3rd
        if joints_2d_3rd is not None:
            vis_3rd = visualize_2d_joints(third_img, joints_2d_3rd, color=(0, 0, 255)) # Red
            
            # Draw Hand BBoxes if available
            if sample.get('left_hand_bbox') is not None:
                x, y, w, h = sample['left_hand_bbox'].astype(int)
                cv2.rectangle(vis_3rd, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if sample.get('right_hand_bbox') is not None:
                x, y, w, h = sample['right_hand_bbox'].astype(int)
                cv2.rectangle(vis_3rd, (x, y), (x+w, y+h), (0, 0, 255), 2)
                
            cv2.imwrite(os.path.join(args.output_dir, f"sample_{idx}_3rd.jpg"), vis_3rd)
        else:
            print(f"Sample {idx}: No 3rd 2D joints")

    print(f"Done! Results saved to {args.output_dir}")

if __name__ == '__main__':
    main()
