import pickle
import numpy as np
import os

pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_fixed_dual_2D.pkl'

print(f"Loading {pkl_path}...")
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

data_list = data['data_list']
print(f"Total items: {len(data_list)}")

# Check Ego 2D joints
ego_visible_counts = []
ego_full_visible = 0
ego_none = 0

# Check 3rd 2D joints
third_visible_counts = []
third_full_visible = 0
third_none = 0

# Check Both
both_full_visible = 0

for item in data_list:
    # Ego
    j2d_ego = item.get('joints_2d_ego')
    if j2d_ego is None:
        ego_none += 1
        ego_vis = 0
    else:
        # Count visible (>= 0)
        # Check if x >= 0 and y >= 0
        vis_mask = (j2d_ego[:, 0] >= 0) & (j2d_ego[:, 1] >= 0)
        ego_vis = np.sum(vis_mask)
        if ego_vis == 55:
            ego_full_visible += 1
    ego_visible_counts.append(ego_vis)

    # 3rd
    j2d_3rd = item.get('joints_2d_3rd')
    if j2d_3rd is None:
        third_none += 1
        third_vis = 0
    else:
        vis_mask = (j2d_3rd[:, 0] >= 0) & (j2d_3rd[:, 1] >= 0)
        third_vis = np.sum(vis_mask)
        if third_vis == 55:
            third_full_visible += 1
    third_visible_counts.append(third_vis)

    # Both
    if ego_vis == 55 and third_vis == 55:
        both_full_visible += 1

print("\n--- Ego View Stats ---")
print(f"None: {ego_none}")
print(f"Full Visible (55/55): {ego_full_visible} ({ego_full_visible/len(data_list)*100:.1f}%)")
print(f"Avg Visible: {np.mean(ego_visible_counts):.1f}")
print(f"Min Visible: {np.min(ego_visible_counts)}")
print(f"Max Visible: {np.max(ego_visible_counts)}")

print("\n--- 3rd View Stats ---")
print(f"None: {third_none}")
print(f"Full Visible (55/55): {third_full_visible} ({third_full_visible/len(data_list)*100:.1f}%)")
print(f"Avg Visible: {np.mean(third_visible_counts):.1f}")

print("\n--- Both Views Stats ---")
print(f"Full Visible in Both: {both_full_visible} ({both_full_visible/len(data_list)*100:.1f}%)")

# Inspect a few Ego failures
print("\n--- Inspecting Ego Failures (first 5) ---")
count = 0
for i, item in enumerate(data_list):
    j2d_ego = item.get('joints_2d_ego')
    if j2d_ego is not None:
        vis_mask = (j2d_ego[:, 0] >= 0) & (j2d_ego[:, 1] >= 0)
        vis_count = np.sum(vis_mask)
        if vis_count < 55:
            print(f"Index {i}: Visible {vis_count}/55")
            # Print indices of invisible joints
            invisible_indices = np.where(~vis_mask)[0]
            print(f"  Invisible joints: {invisible_indices}")
            count += 1
            if count >= 5:
                break

# Check Ego 2D joints (Relaxed: Ignore Head/Face)
ego_relaxed_visible_counts = []
ego_relaxed_full_visible = 0

# Indices to ignore: 15 (Head), 22 (Jaw), 23 (L_Eye), 24 (R_Eye)
ignore_indices = [15, 22, 23, 24]
check_indices = [i for i in range(55) if i not in ignore_indices]

for item in data_list:
    # Ego
    j2d_ego = item.get('joints_2d_ego')
    if j2d_ego is not None:
        # Check only specific indices
        j2d_subset = j2d_ego[check_indices]
        vis_mask = (j2d_subset[:, 0] >= 0) & (j2d_subset[:, 1] >= 0)
        vis_count = np.sum(vis_mask)
        if vis_count == len(check_indices):
            ego_relaxed_full_visible += 1
        ego_relaxed_visible_counts.append(vis_count)

print("\n--- Ego View Stats (Relaxed: Ignore Head/Face) ---")
print(f"Full Visible ({len(check_indices)}/{len(check_indices)}): {ego_relaxed_full_visible} ({ego_relaxed_full_visible/len(data_list)*100:.1f}%)")

# Both Relaxed
both_relaxed_full_visible = 0
for item in data_list:
    j2d_ego = item.get('joints_2d_ego')
    j2d_3rd = item.get('joints_2d_3rd')
    
    if j2d_ego is not None and j2d_3rd is not None:
        # Ego check
        j2d_ego_subset = j2d_ego[check_indices]
        ego_vis = np.all((j2d_ego_subset[:, 0] >= 0) & (j2d_ego_subset[:, 1] >= 0))
        
        # 3rd check (Strict 55)
        third_vis = np.all((j2d_3rd[:, 0] >= 0) & (j2d_3rd[:, 1] >= 0))
        
        if ego_vis and third_vis:
            both_relaxed_full_visible += 1

print("\n--- Both Views Stats (Ego Relaxed + 3rd Strict) ---")
print(f"Full Visible in Both: {both_relaxed_full_visible} ({both_relaxed_full_visible/len(data_list)*100:.1f}%)")
