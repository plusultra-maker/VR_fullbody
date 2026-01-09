#!/usr/bin/env python3
"""
Script to visualize 2D joint projections and hand crops from the generated PKL file.
This is to verify the accuracy of the projections and the hand bounding boxes.
"""

import os
import sys
import cv2
import pickle
import random
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path

def draw_joints(img, joints, color=(0, 0, 255), radius=3, indices=None):
    """Draw 2D joints on image."""
    vis_img = img.copy()
    if joints is None:
        return vis_img
    
    if indices is None:
        indices = range(len(joints))
        
    for idx in indices:
        if idx >= len(joints):
            continue
        pt = joints[idx]
        # Check if joint is visible (not [-1, -1])
        if pt[0] >= 0 and pt[1] >= 0:
            cv2.circle(vis_img, (int(pt[0]), int(pt[1])), radius, color, -1)
            
    return vis_img

def draw_bbox(img, bbox, color=(0, 255, 0), label=None):
    """Draw bounding box on image."""
    vis_img = img.copy()
    if bbox is None:
        return vis_img
        
    x, y, w, h = bbox.astype(int)
    cv2.rectangle(vis_img, (x, y), (x+w, y+h), color, 2)
    
    if label:
        cv2.putText(vis_img, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
    return vis_img

def crop_and_draw_hand(img, bbox, joints, joint_indices, padding=0):
    """
    Crop the hand image based on bbox and draw relevant joints.
    Returns the cropped image with joints drawn.
    """
    if img is None or bbox is None or joints is None:
        return None
        
    x, y, w, h = bbox.astype(int)
    
    # Ensure bbox is within image bounds
    img_h, img_w = img.shape[:2]
    x = max(0, x)
    y = max(0, y)
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    
    if w <= 0 or h <= 0:
        return None
        
    # Crop
    crop_img = img[y:y+h, x:x+w].copy()
    
    # Draw joints on crop (adjust coordinates)
    for idx in joint_indices:
        if idx >= len(joints):
            continue
        pt = joints[idx]
        if pt[0] >= 0 and pt[1] >= 0:
            # Transform to crop coordinates
            crop_x = int(pt[0] - x)
            crop_y = int(pt[1] - y)
            
            # Check if point is inside crop
            if 0 <= crop_x < w and 0 <= crop_y < h:
                cv2.circle(crop_img, (crop_x, crop_y), 3, (0, 255, 255), -1) # Yellow joints
                
    return crop_img

def main():
    parser = argparse.ArgumentParser(description="Visualize PKL data: 2D projections and Hand Crops")
    parser.add_argument('--pkl', type=str, required=True, help='Path to dataset PKL')
    parser.add_argument('--pov_img_dir', type=str, required=True, help='Directory for Ego images')
    parser.add_argument('--third_img_dir', type=str, required=True, help='Directory for 3rd view images')
    parser.add_argument('--output_dir', type=str, default='vis_check_output', help='Output directory for visualizations')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to visualize')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create subdirectories
    full_vis_dir = os.path.join(args.output_dir, 'full_images')
    crops_vis_dir = os.path.join(args.output_dir, 'hand_crops')
    os.makedirs(full_vis_dir, exist_ok=True)
    os.makedirs(crops_vis_dir, exist_ok=True)
    
    print(f"Loading PKL: {args.pkl}")
    if not os.path.exists(args.pkl):
        print(f"Error: PKL file not found: {args.pkl}")
        return

    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict) and 'data_list' in data:
        data_list = data['data_list']
    else:
        data_list = data # Assume list if not dict with data_list key
        
    print(f"Total samples in PKL: {len(data_list)}")
    
    # Select Samples
    num_samples = min(args.num_samples, len(data_list))
    indices = random.sample(range(len(data_list)), num_samples)
    indices.sort()
    
    print(f"Visualizing {num_samples} samples...")
    
    # Joint Indices Definition
    # Left Hand: Wrist 20, Fingers 25-39
    left_hand_indices = [20] + list(range(25, 40))
    # Right Hand: Wrist 21, Fingers 40-54
    right_hand_indices = [21] + list(range(40, 55))
    
    for idx in tqdm(indices, desc="Processing"):
        sample = data_list[idx]
        
        # Paths
        pov_rel_path = sample.get('pov_img_path')
        third_rel_path = sample.get('3rd_img_path')
        
        if not pov_rel_path or not third_rel_path:
            print(f"Skipping sample {idx}: Missing image paths")
            continue
            
        # Extract base names for naming output files
        pov_name = os.path.splitext(os.path.basename(pov_rel_path))[0]
        third_name = os.path.splitext(os.path.basename(third_rel_path))[0]
            
        pov_path = os.path.join(args.pov_img_dir, pov_rel_path)
        third_path = os.path.join(args.third_img_dir, third_rel_path)
        
        # Load Images
        if not os.path.exists(pov_path):
            print(f"Missing POV image: {pov_path}")
            continue
        if not os.path.exists(third_path):
            print(f"Missing 3rd image: {third_path}")
            continue
            
        pov_img = cv2.imread(pov_path)
        third_img = cv2.imread(third_path)
        
        if pov_img is None or third_img is None:
            print(f"Failed to read images for sample {idx}")
            continue
            
        # Get Data
        joints_2d_ego = sample.get('joints_2d_ego')
        joints_2d_3rd = sample.get('joints_2d_3rd')
        
        bbox_ego_left = sample.get('bbox_ego_left_hand')
        bbox_ego_right = sample.get('bbox_ego_right_hand')
        bbox_3rd_left = sample.get('left_hand_bbox')
        bbox_3rd_right = sample.get('right_hand_bbox')
        
        # ==========================================
        # 1. Visualize Full Images (Ego & 3rd)
        # ==========================================
        
        # --- Ego View ---
        vis_ego = pov_img.copy()
        if joints_2d_ego is not None:
            vis_ego = draw_joints(vis_ego, joints_2d_ego, color=(0, 255, 255)) # Yellow
        
        if bbox_ego_left is not None:
            vis_ego = draw_bbox(vis_ego, bbox_ego_left, color=(0, 255, 0), label="L_Hand")
        if bbox_ego_right is not None:
            vis_ego = draw_bbox(vis_ego, bbox_ego_right, color=(0, 0, 255), label="R_Hand")
            
        cv2.imwrite(os.path.join(full_vis_dir, f"{pov_name}_vis.jpg"), vis_ego)
        
        # --- 3rd View ---
        vis_3rd = third_img.copy()
        if joints_2d_3rd is not None:
            vis_3rd = draw_joints(vis_3rd, joints_2d_3rd, color=(0, 0, 255)) # Red
            
        if bbox_3rd_left is not None:
            vis_3rd = draw_bbox(vis_3rd, bbox_3rd_left, color=(0, 255, 0), label="L_Hand")
        if bbox_3rd_right is not None:
            vis_3rd = draw_bbox(vis_3rd, bbox_3rd_right, color=(0, 0, 255), label="R_Hand")
            
        cv2.imwrite(os.path.join(full_vis_dir, f"{third_name}_vis.jpg"), vis_3rd)
        
        # ==========================================
        # 2. Visualize Hand Crops
        # ==========================================
        
        # --- Ego Left Hand ---
        crop_ego_left = crop_and_draw_hand(pov_img, bbox_ego_left, joints_2d_ego, left_hand_indices)
        if crop_ego_left is not None:
            cv2.imwrite(os.path.join(crops_vis_dir, f"{pov_name}_crop_left.jpg"), crop_ego_left)
            
        # --- Ego Right Hand ---
        crop_ego_right = crop_and_draw_hand(pov_img, bbox_ego_right, joints_2d_ego, right_hand_indices)
        if crop_ego_right is not None:
            cv2.imwrite(os.path.join(crops_vis_dir, f"{pov_name}_crop_right.jpg"), crop_ego_right)
            
        # --- 3rd Left Hand ---
        crop_3rd_left = crop_and_draw_hand(third_img, bbox_3rd_left, joints_2d_3rd, left_hand_indices)
        if crop_3rd_left is not None:
            cv2.imwrite(os.path.join(crops_vis_dir, f"{third_name}_crop_left.jpg"), crop_3rd_left)
            
        # --- 3rd Right Hand ---
        crop_3rd_right = crop_and_draw_hand(third_img, bbox_3rd_right, joints_2d_3rd, right_hand_indices)
        if crop_3rd_right is not None:
            cv2.imwrite(os.path.join(crops_vis_dir, f"{third_name}_crop_right.jpg"), crop_3rd_right)

    print(f"Done! Results saved to {args.output_dir}")

if __name__ == '__main__':
    main()
