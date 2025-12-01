#!/usr/bin/env python3
"""
Visualize Joint Predictions (Body + Hands)
Adapted for BedlamDualViewJointPoseWithHand model.

Usage:
    python tools/visualize_joint_predictions.py --pkl ./visualizations/joint_val_predictions/val_predictions.pkl
"""

import pickle
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import argparse
import os
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# === Body (29 joints) Definition ===
# 0-24: Standard SMPLX Body
# 25: Left Index1
# 26: Left Pinky1
# 27: Right Index1
# 28: Right Pinky1
BODY_JOINT_NAMES = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
    'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
    'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplx', 'right_eye_smplx',
    'left_index1', 'left_pinky1', 'right_index1', 'right_pinky1'
]

BODY_CHAINS = [
    [0, 1, 4, 7, 10],     # pelvis -> left leg
    [0, 2, 5, 8, 11],     # pelvis -> right leg
    [0, 3, 6, 9, 12, 15], # pelvis -> spine -> head
    [12, 13, 16, 18, 20], # neck -> left arm
    [12, 14, 17, 19, 21], # neck -> right arm
    [15, 22],             # head -> jaw (approx)
    [15, 23],             # head -> left eye
    [15, 24],             # head -> right eye
    # Extra hand anchors
    [20, 25],             # left wrist -> left index1
    [20, 26],             # left wrist -> left pinky1
    [21, 27],             # right wrist -> right index1
    [21, 28],             # right wrist -> right pinky1
]

# === Hand Local Joints (16 joints) Definition ===
# 0-14: Fingers (Index1-3, Middle1-3, Pinky1-3, Ring1-3, Thumb1-3)
# 15: Elbow (relative to wrist)
# Wrist is at (0,0,0)
HAND_JOINT_NAMES = [
    'index1', 'index2', 'index3',
    'middle1', 'middle2', 'middle3',
    'pinky1', 'pinky2', 'pinky3',
    'ring1', 'ring2', 'ring3',
    'thumb1', 'thumb2', 'thumb3',
    'elbow'
]

# Chains connecting wrist (0,0,0) to fingers and elbow
HAND_CHAINS_WITH_WRIST = [
    ['wrist', 0, 1, 2],    # index: wrist -> index1..3
    ['wrist', 3, 4, 5],    # middle
    ['wrist', 6, 7, 8],    # pinky
    ['wrist', 9, 10, 11],  # ring
    ['wrist', 12, 13, 14], # thumb
    ['wrist', 15]          # wrist -> elbow
]

def get_connections_from_chains(chains, joint_map=None):
    connections = []
    for chain in chains:
        for i in range(len(chain) - 1):
            start = chain[i]
            end = chain[i+1]
            if joint_map:
                if isinstance(start, str) and start in joint_map:
                    start = joint_map[start]
                if isinstance(end, str) and end in joint_map:
                    end = joint_map[end]
            connections.append((start, end))
    return connections

def create_skeleton_trace(joints, connections, color, name, joint_names=None, marker_size=4):
    # joints: (N, 3)
    x, y, z = joints[:, 0], joints[:, 1], joints[:, 2]
    
    # Lines
    xe, ye, ze = [], [], []
    for start, end in connections:
        if isinstance(start, int) and isinstance(end, int):
            if start < len(joints) and end < len(joints):
                xe += [x[start], x[end], None]
                ye += [y[start], y[end], None]
                ze += [z[start], z[end], None]
            
    line_trace = go.Scatter3d(
        x=xe, y=ye, z=ze,
        mode='lines',
        line=dict(color=color, width=2),
        name=name,
        showlegend=False
    )
    
    # Markers
    hover_text = [f"{i}: {n}" for i, n in enumerate(joint_names)] if joint_names else None
    
    marker_trace = go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(size=marker_size, color=color),
        name=name,
        text=hover_text,
        hovertemplate='%{text}<extra></extra>',
        showlegend=True
    )
    
    return line_trace, marker_trace

def visualize_comparison(gt_joints, pred_joints, joint_type, title, output_file):
    gt_joints = np.asarray(gt_joints)
    pred_joints = np.asarray(pred_joints)
    
    if joint_type == 'body':
        connections = get_connections_from_chains(BODY_CHAINS)
        joint_names = BODY_JOINT_NAMES
        marker_size = 4
    elif joint_type in ['left_hand', 'right_hand']:
        # Add wrist at 0,0,0
        def _add_wrist(j):
            if j.shape[0] == 16:
                return np.vstack([np.zeros((1, 3)), j])
            return j
        
        gt_joints = _add_wrist(gt_joints)
        pred_joints = _add_wrist(pred_joints)
        
        # Map 'wrist' to index 0, shift others by +1
        joint_map = {'wrist': 0}
        # Original indices 0-15 become 1-16
        # We need to adjust chains
        adjusted_chains = []
        for chain in HAND_CHAINS_WITH_WRIST:
            new_chain = []
            for node in chain:
                if node == 'wrist':
                    new_chain.append(0)
                else:
                    new_chain.append(node + 1)
            adjusted_chains.append(new_chain)
            
        connections = get_connections_from_chains(adjusted_chains)
        joint_names = ['wrist'] + HAND_JOINT_NAMES
        marker_size = 6
    else:
        raise ValueError(f"Unknown joint type: {joint_type}")

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=('Ground Truth', 'Prediction')
    )
    
    # GT
    gt_line, gt_marker = create_skeleton_trace(
        gt_joints, connections, color='blue', name='GT',
        joint_names=joint_names, marker_size=marker_size
    )
    fig.add_trace(gt_line, row=1, col=1)
    fig.add_trace(gt_marker, row=1, col=1)
    
    # Pred
    pred_line, pred_marker = create_skeleton_trace(
        pred_joints, connections, color='red', name='Pred',
        joint_names=joint_names, marker_size=marker_size
    )
    fig.add_trace(pred_line, row=1, col=2)
    fig.add_trace(pred_marker, row=1, col=2)
    
    # Error
    try:
        min_len = min(len(pred_joints), len(gt_joints))
        error = np.sqrt(np.sum((pred_joints[:min_len] - gt_joints[:min_len])**2, axis=-1))
        mean_error = error.mean()
    except:
        mean_error = 0.0
        
    # Layout
    all_joints = np.concatenate([gt_joints, pred_joints], axis=0)
    max_range = np.abs(all_joints).max() * 1.1
    if max_range < 0.1: max_range = 0.5
    
    for col in [1, 2]:
        fig.update_scenes(
            dict(
                xaxis=dict(range=[-max_range, max_range], title='X'),
                yaxis=dict(range=[-max_range, max_range], title='Y'),
                zaxis=dict(range=[-max_range, max_range], title='Z'),
                aspectmode='cube'
            ),
            row=1, col=col
        )
        
    fig.update_layout(
        title=f'{title}<br>MPJPE: {mean_error:.4f} mm',
        height=600, width=1200,
        hovermode='closest'
    )
    
    fig.write_html(output_file)
    return mean_error

def visualize_wholebody(sample, output_file):
    """Stitch hands to body and visualize whole body"""
    
    # Get Body Joints (29)
    if 'pred_joints_body' not in sample or 'gt_joints_body' not in sample:
        return
    
    pred_body = sample['pred_joints_body']
    gt_body = sample['gt_joints_body']
    
    # Get Hand Joints (16)
    pred_lhand = sample.get('pred_joints_left_hand')
    gt_lhand = sample.get('gt_joints_left_hand')
    pred_rhand = sample.get('pred_joints_right_hand')
    gt_rhand = sample.get('gt_joints_right_hand')
    
    # Helper to stitch
    def stitch_hand(body_joints, hand_joints, wrist_idx):
        if hand_joints is None:
            return body_joints, []
        
        # Hand joints are local to wrist (0,0,0)
        # But wait, hand_joints includes elbow at index 15.
        # We only want to attach the fingers (0-14) to the body wrist.
        # The wrist position in body is body_joints[wrist_idx]
        
        wrist_pos = body_joints[wrist_idx]
        
        # Transform hand joints: hand_global = hand_local + wrist_pos
        # We only take the 15 finger joints (0-14)
        fingers_local = hand_joints[:15]
        fingers_global = fingers_local + wrist_pos
        
        # We append these 15 joints to the body
        new_body = np.concatenate([body_joints, fingers_global], axis=0)
        
        # Return new body and the indices of the added fingers
        start_idx = len(body_joints)
        finger_indices = list(range(start_idx, start_idx + 15))
        return new_body, finger_indices

    # Stitch Pred
    pred_full = pred_body
    # Left Hand (Wrist idx 20)
    pred_full, pred_l_indices = stitch_hand(pred_full, pred_lhand, 20)
    # Right Hand (Wrist idx 21)
    pred_full, pred_r_indices = stitch_hand(pred_full, pred_rhand, 21)
    
    # Stitch GT
    gt_full = gt_body
    gt_full, gt_l_indices = stitch_hand(gt_full, gt_lhand, 20)
    gt_full, gt_r_indices = stitch_hand(gt_full, gt_rhand, 21)
    
    # Create Chains
    # Base Body Chains
    full_chains = [c for c in BODY_CHAINS]
    
    # Add Hand Chains
    # Hand local chains (0-14) need to be mapped to the new indices
    # Local chain: 0->1->2->3 (Index finger). 0 is Index1.
    # Wait, in HAND_CHAINS_WITH_WRIST, 'wrist' connects to 0 (Index1).
    # Here, 'wrist' is body joint 20/21.
    # 0 (Index1) is the first added joint.
    
    # Local finger chains (excluding wrist and elbow)
    # Index: 0-1-2
    # Middle: 3-4-5
    # Pinky: 6-7-8
    # Ring: 9-10-11
    # Thumb: 12-13-14
    
    FINGER_CHAINS = [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
        [12, 13, 14]
    ]
    
    # Left Hand Connections
    if pred_l_indices:
        # Connect Wrist (20) to finger bases
        # Bases are indices 0, 3, 6, 9, 12 in the local 15-joint array
        # Which correspond to pred_l_indices[0], pred_l_indices[3], etc.
        bases = [0, 3, 6, 9, 12]
        for b in bases:
            full_chains.append([20, pred_l_indices[b]])
            
        # Connect fingers
        for chain in FINGER_CHAINS:
            global_chain = [pred_l_indices[i] for i in chain]
            full_chains.append(global_chain)
            
    # Right Hand Connections
    if pred_r_indices:
        # Connect Wrist (21) to finger bases
        bases = [0, 3, 6, 9, 12]
        for b in bases:
            full_chains.append([21, pred_r_indices[b]])
            
        # Connect fingers
        for chain in FINGER_CHAINS:
            global_chain = [pred_r_indices[i] for i in chain]
            full_chains.append(global_chain)

    connections = get_connections_from_chains(full_chains)
    
    # Visualize
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=('Ground Truth WholeBody', 'Prediction WholeBody')
    )
    
    # GT
    gt_line, gt_marker = create_skeleton_trace(
        gt_full, connections, color='blue', name='GT',
        marker_size=3
    )
    fig.add_trace(gt_line, row=1, col=1)
    fig.add_trace(gt_marker, row=1, col=1)
    
    # Pred
    pred_line, pred_marker = create_skeleton_trace(
        pred_full, connections, color='red', name='Pred',
        marker_size=3
    )
    fig.add_trace(pred_line, row=1, col=2)
    fig.add_trace(pred_marker, row=1, col=2)
    
    # Layout
    all_joints = np.concatenate([gt_full, pred_full], axis=0)
    max_range = np.abs(all_joints).max() * 1.1
    if max_range < 0.1: max_range = 0.5
    
    for col in [1, 2]:
        fig.update_scenes(
            dict(
                xaxis=dict(range=[-max_range, max_range], title='X'),
                yaxis=dict(range=[-max_range, max_range], title='Y'),
                zaxis=dict(range=[-max_range, max_range], title='Z'),
                aspectmode='cube'
            ),
            row=1, col=col
        )
        
    fig.update_layout(
        title=f'WholeBody Visualization',
        height=800, width=1600,
        hovermode='closest'
    )
    
    fig.write_html(output_file)


def visualize_images(pov_path, third_path, output_file):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    if os.path.exists(pov_path):
        axes[0].imshow(Image.open(pov_path))
        axes[0].set_title('POV')
    else:
        axes[0].text(0.5, 0.5, 'Not Found')
    axes[0].axis('off')
    
    if os.path.exists(third_path):
        axes[1].imshow(Image.open(third_path))
        axes[1].set_title('Third Person')
    else:
        axes[1].text(0.5, 0.5, 'Not Found')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default='./visualizations/joint_val_predictions_viz')
    parser.add_argument('--samples', type=int, default=20)
    args = parser.parse_args()
    
    print(f"Loading {args.pkl}...")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
        
    # Flatten batches if necessary
    samples = []
    if isinstance(data, list):
        if len(data) == 0:
            print("Data list is empty")
            return

        first_item = data[0]
        if isinstance(first_item, dict):
            # Check if it's a list of samples or a list of batches
            # We check a known key or just check if values are lists/arrays
            is_batch = False
            for k, v in first_item.items():
                if isinstance(v, (list, np.ndarray)) and len(v) > 0:
                    # If it's a batch, usually all relevant fields are lists/arrays of same length
                    # But here we might have mixed types.
                    # Let's check if 'sample_idx' is present and what type it is
                    if k == 'sample_idx':
                        if isinstance(v, (list, np.ndarray)):
                            is_batch = True
                        break
            
            # Fallback heuristic: if the list length is small (e.g. num_batches) and items are large dicts?
            # Actually, if it was saved by dataset.evaluate, it is a list of samples.
            # If it was saved by mmcv.dump(outputs), it might be a list of batches (outputs from each gpu/step).
            
            # Let's try to determine based on the structure of the first item
            # If 'sample_idx' is an int, it's definitely a sample.
            if 'sample_idx' in first_item and isinstance(first_item['sample_idx'], int):
                samples = data
            else:
                # Assume it's a list of batches
                for batch in data:
                    if isinstance(batch, dict):
                        keys = list(batch.keys())
                        if not keys: continue
                        
                        # Try to determine batch size from a list/array value
                        batch_size = 1
                        for k, v in batch.items():
                            if isinstance(v, (list, np.ndarray)):
                                batch_size = len(v)
                                break
                        
                        # If we found a list/array, assume it's a batch
                        if batch_size > 1 or (batch_size == 1 and isinstance(batch[keys[0]], (list, np.ndarray))):
                             for i in range(batch_size):
                                sample = {}
                                for k, v in batch.items():
                                    if isinstance(v, (list, np.ndarray)) and len(v) == batch_size:
                                        sample[k] = v[i]
                                    else:
                                        sample[k] = v 
                                samples.append(sample)
                        else:
                             # It might be a single sample dict
                             samples.append(batch)
                    else:
                        samples.append(batch)
        else:
             # List of something else?
             pass
    elif isinstance(data, dict):
        # Single batch or single sample?
        # Treat as single batch
        batch = data
        keys = list(batch.keys())
        if keys:
            batch_size = 1
            for k, v in batch.items():
                if isinstance(v, (list, np.ndarray)):
                    batch_size = len(v)
                    break
            
            for i in range(batch_size):
                sample = {}
                for k, v in batch.items():
                    if isinstance(v, (list, np.ndarray)) and len(v) == batch_size:
                        sample[k] = v[i]
                    else:
                        sample[k] = v
                samples.append(sample)
    else:
        print("Unknown data format")
        return

    print(f"Found {len(samples)} samples. Visualizing {min(len(samples), args.samples)}...")
    
    output_dir = Path(args.output_dir)
    (output_dir / 'images').mkdir(parents=True, exist_ok=True)
    (output_dir / 'html').mkdir(parents=True, exist_ok=True)
    
    for i, sample in enumerate(samples[:args.samples]):
        print(f"Processing sample {i}...")
        
        # Images
        pov_path = sample.get('pov_image_file', '')
        third_path = sample.get('third_image_file', '')
        if pov_path and third_path:
            visualize_images(pov_path, third_path, str(output_dir / 'images' / f'sample_{i:04d}.png'))
            
        # Body
        if 'pred_joints_body' in sample and 'gt_joints_body' in sample:
            visualize_comparison(
                sample['gt_joints_body'],
                sample['pred_joints_body'],
                'body',
                f'Sample {i} Body (29 joints)',
                str(output_dir / 'html' / f'sample_{i:04d}_body.html')
            )
            
        # Left Hand
        if 'pred_joints_left_hand' in sample and 'gt_joints_left_hand' in sample:
            visualize_comparison(
                sample['gt_joints_left_hand'],
                sample['pred_joints_left_hand'],
                'left_hand',
                f'Sample {i} Left Hand (16 joints)',
                str(output_dir / 'html' / f'sample_{i:04d}_left_hand.html')
            )

        # Right Hand
        if 'pred_joints_right_hand' in sample and 'gt_joints_right_hand' in sample:
            visualize_comparison(
                sample['gt_joints_right_hand'],
                sample['pred_joints_right_hand'],
                'right_hand',
                f'Sample {i} Right Hand (16 joints)',
                str(output_dir / 'html' / f'sample_{i:04d}_right_hand.html')
            )
            
        # Whole Body
        visualize_wholebody(sample, str(output_dir / 'html' / f'sample_{i:04d}_wholebody.html'))

    print(f"Done. Results in {output_dir}")

if __name__ == '__main__':
    main()
