#!/usr/bin/env python3
"""
Analyze Hand Visibility Distribution in BEDLAM Dual-View Dataset

This script loads the train and val PKL files and analyzes the distribution of 
hand visibility scores (0.0 to 1.0) for both Ego and 3rd views.

It calculates:
1. Percentage of fully visible hands (score = 1.0)
2. Percentage of fully occluded hands (score = 0.0)
3. Distribution histograms

Usage:
    python scripts/dataset_preprocess/analyze_hand_visibility_distribution.py \
        --train_pkl /path/to/train.pkl \
        --val_pkl /path/to/val.pkl \
        --output_dir /path/to/output_plots
"""

import argparse
import pickle
import os
import numpy as np
from collections import defaultdict

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not found. Plots will not be generated.")

def load_pkl(pkl_path):
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data['data_list']

def analyze_visibility(data_list, split_name):
    print(f"\nAnalyzing {split_name} set ({len(data_list)} samples)...")
    
    stats = defaultdict(list)
    
    keys = [
        'left_hand_visibility_3rd', 
        'right_hand_visibility_3rd', 
        'left_hand_visibility_ego', 
        'right_hand_visibility_ego'
    ]
    
    # Extract data
    for item in data_list:
        for key in keys:
            # Handle missing keys (default to 1.0 if not present, though they should be there)
            val = item.get(key, 1.0)
            stats[key].append(val)
            
    # Convert to numpy arrays
    results = {}
    for key in keys:
        results[key] = np.array(stats[key])
        
    # Print Statistics
    print(f"{'Metric':<30} | {'Mean':<6} | {'Zero (0.0)':<10} | {'Full (1.0)':<10} | {'Partial':<10}")
    print("-" * 85)
    
    for key in keys:
        vals = results[key]
        mean_val = np.mean(vals)
        
        # Counts
        count_zero = np.sum(vals <= 0.01) # Allow small epsilon
        count_full = np.sum(vals >= 0.99)
        count_partial = len(vals) - count_zero - count_full
        
        # Percentages
        pct_zero = (count_zero / len(vals)) * 100
        pct_full = (count_full / len(vals)) * 100
        pct_partial = (count_partial / len(vals)) * 100
        
        print(f"{key:<30} | {mean_val:.4f} | {pct_zero:5.1f}%    | {pct_full:5.1f}%    | {pct_partial:5.1f}%")
        
    return results

def plot_distributions(train_results, val_results, output_dir):
    if not MATPLOTLIB_AVAILABLE:
        print("Skipping plots because matplotlib is not installed.")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    keys = [
        'left_hand_visibility_3rd', 
        'right_hand_visibility_3rd', 
        'left_hand_visibility_ego', 
        'right_hand_visibility_ego'
    ]
    
    # Plot combined histograms
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, key in enumerate(keys):
        ax = axes[i]
        
        # Plot Train
        ax.hist(train_results[key], bins=20, range=(0, 1), alpha=0.5, label='Train', density=True, color='blue')
        # Plot Val
        ax.hist(val_results[key], bins=20, range=(0, 1), alpha=0.5, label='Val', density=True, color='orange')
        
        ax.set_title(key)
        ax.set_xlabel('Visibility Score')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'visibility_distribution.png')
    plt.savefig(save_path)
    print(f"\nSaved distribution plot to {save_path}")
    
    # Plot detailed breakdown (Zero vs Full vs Partial)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    splits = [('Train', train_results), ('Val', val_results)]
    
    for i, (split_name, results) in enumerate(splits):
        ax = axes[i]
        
        categories = ['Zero (<0.01)', 'Partial', 'Full (>0.99)']
        x = np.arange(len(keys))
        width = 0.25
        
        zeros = []
        partials = []
        fulls = []
        
        for key in keys:
            vals = results[key]
            c_zero = np.sum(vals <= 0.01)
            c_full = np.sum(vals >= 0.99)
            c_partial = len(vals) - c_zero - c_full
            
            zeros.append(c_zero / len(vals))
            partials.append(c_partial / len(vals))
            fulls.append(c_full / len(vals))
            
        ax.bar(x - width, zeros, width, label='Zero', color='red', alpha=0.7)
        ax.bar(x, partials, width, label='Partial', color='yellow', alpha=0.7)
        ax.bar(x + width, fulls, width, label='Full', color='green', alpha=0.7)
        
        ax.set_ylabel('Proportion')
        ax.set_title(f'{split_name} Set Breakdown')
        ax.set_xticks(x)
        ax.set_xticklabels([k.replace('_visibility_', '\n') for k in keys], rotation=0)
        ax.set_ylim(0, 1.0)
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)
        
    plt.tight_layout()
    save_path_bar = os.path.join(output_dir, 'visibility_breakdown.png')
    plt.savefig(save_path_bar)
    print(f"Saved breakdown bar chart to {save_path_bar}")

def main():
    parser = argparse.ArgumentParser(description='Analyze Hand Visibility Distribution')
    parser.add_argument('--train_pkl', type=str, required=True, help='Path to train PKL')
    parser.add_argument('--val_pkl', type=str, required=True, help='Path to val PKL')
    parser.add_argument('--output_dir', type=str, default='vis_analysis', help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Load Data
    train_list = load_pkl(args.train_pkl)
    val_list = load_pkl(args.val_pkl)
    
    # Analyze
    train_results = analyze_visibility(train_list, "Train")
    val_results = analyze_visibility(val_list, "Val")
    
    # Plot
    plot_distributions(train_results, val_results, args.output_dir)

if __name__ == '__main__':
    main()
