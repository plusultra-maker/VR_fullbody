import os
import cv2
import pickle
import random
import argparse
import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm
from pathlib import Path

def get_wholebody_connections():
    """Defines connections for 55-joint model."""
    connections = []
    
    # Body (0-24)
    # 0 (Pelvis) -> 1 (L_Hip), 2 (R_Hip), 3 (Spine1)
    # 1 -> 4 (L_Knee) -> 7 (L_Ankle) -> 10 (L_Foot)
    # 2 -> 5 (R_Knee) -> 8 (R_Ankle) -> 11 (R_Foot)
    # 3 -> 6 (Spine2) -> 9 (Spine3) -> 12 (Neck) -> 15 (Head)
    # 9 (Spine3) -> 13 (L_Collar) -> 16 (L_Shoulder) -> 18 (L_Elbow) -> 20 (L_Wrist)
    # 9 (Spine3) -> 14 (R_Collar) -> 17 (R_Shoulder) -> 19 (R_Elbow) -> 21 (R_Wrist)
    # 15 (Head) -> 22 (Jaw), 23 (LEye), 24 (REye)
    body_conns = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (4, 7), (7, 10),
        (2, 5), (5, 8), (8, 11),
        (3, 6), (6, 9), (9, 12), (12, 15),
        (9, 13), (13, 16), (16, 18), (18, 20),
        (9, 14), (14, 17), (17, 19), (19, 21),
        (15, 22), (15, 23), (15, 24)
    ]
    connections.extend(body_conns)
    
    # Hand Joint offsets (relative to wrist)
    # Thumb: 0,1,2; Index: 3,4,5; Middle: 6,7,8; Ring: 9,10,11; Pinky: 12,13,14
    
    # Left Hand (25-39) attached to L_Wrist (20)
    l_wrist = 20
    l_start = 25
    for i in range(5): # 5 fingers
        base = l_start + i*3
        connections.append((l_wrist, base))
        connections.append((base, base+1))
        connections.append((base+1, base+2))

    # Right Hand (40-54) attached to R_Wrist (21)
    r_wrist = 21
    r_start = 40
    for i in range(5):
        base = r_start + i*3
        connections.append((r_wrist, base))
        connections.append((base, base+1))
        connections.append((base+1, base+2))

    return connections

def visualize_3d_joints_interactive(joints_3d, title, output_html):
    """Generates interactive 3D scatter plot of joints with connections."""
    if joints_3d is None:
        return

    x = joints_3d[:, 0]
    y = joints_3d[:, 1]
    z = joints_3d[:, 2]

    # Connections
    connections = get_wholebody_connections()
    edge_x, edge_y, edge_z = [], [], []
    
    for start, end in connections:
        if start < len(joints_3d) and end < len(joints_3d):
            edge_x.extend([x[start], x[end], None])
            edge_y.extend([y[start], y[end], None])
            edge_z.extend([z[start], z[end], None])

    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='blue', width=2),
        hoverinfo='none',
        name='Skeleton'
    )

    node_trace = go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers+text',
        marker=dict(size=4, color='red'),
        text=[str(i) for i in range(len(joints_3d))],
        textposition="top center",
        name='Joints'
    )

    max_range = np.array([
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min()
    ]).max() / 2.0
    max_range = max(max_range, 0.1)

    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5

    layout = go.Layout(
        title=title,
        scene=dict(
            xaxis=dict(range=[mid_x - max_range, mid_x + max_range], title='X'),
            yaxis=dict(range=[mid_y - max_range, mid_y + max_range], title='Y'),
            zaxis=dict(range=[mid_z - max_range, mid_z + max_range], title='Z'),
            aspectmode='cube'
        ),
        width=800, height=600,
    )

    fig = go.Figure(data=[edge_trace, node_trace], layout=layout)
    fig.write_html(output_html)

def draw_joints_2d(img, joints_2d, color=(0, 0, 255)):
    if joints_2d is None:
        return img
    vis = img.copy()
    for i, pt in enumerate(joints_2d):
        if pt[0] > 0 and pt[1] > 0: # Check for validity
             cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, color, -1)
    return vis

def draw_bbox(img, bbox, color=(0, 255, 0), label=None):
    if bbox is None:
        return img
    vis = img.copy()
    x, y, w, h = map(int, bbox[:4])
    cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
    if label:
        cv2.putText(vis, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return vis

def crop_bbox(img, bbox):
    if bbox is None or img is None:
        return None
    x, y, w, h = map(int, bbox[:4])
    H, W = img.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(W, x+w)
    y2 = min(H, y+h)
    
    if x1 >= x2 or y1 >= y2:
        return None
        
    return img[y1:y2, x1:x2]

def resolve_image_path(base_dir, relative_path):
    """
    Attempts to find the image file.
    1. Direct join
    2. Try stripping prefix (prefix is assumed to be dir name + '_')
    """
    # 1. Direct join
    path1 = os.path.join(base_dir, relative_path)
    if os.path.exists(path1):
        return path1
    
    # 2. Try to strip 'SEQ_xxxx...' prefix logic
    # The prefix usually ends with 'seq_'. 
    # Let's find 'seq_' in the relative path and take everything from there.
    if 'seq_' in relative_path:
        parts = relative_path.split('seq_', 1) # Split on first occurrence
        if len(parts) > 1:
            suffix = 'seq_' + parts[1]
            path2 = os.path.join(base_dir, suffix)
            if os.path.exists(path2):
                return path2
                
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True)
    parser.add_argument('--pov_img_dir', required=True)
    parser.add_argument('--third_img_dir', required=True)
    parser.add_argument('--output_dir', default='debug_vis_output')
    parser.add_argument('--num_samples', type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    
    total = len(data_list)
    indices = list(range(total))
    random.shuffle(indices)
    selected_indices = indices[:args.num_samples]
    
    print(f"Visualizing {len(selected_indices)} samples out of {total}...")
    
    html_content = ["<html><head><title>Debug Visualization</title>"]
    html_content.append("<style>body{font-family:Arial;} table{border-collapse:collapse;} td,th{padding:8px;text-align:center;} .vis-high{color:green;font-weight:bold;} .vis-low{color:red;font-weight:bold;} .vis-med{color:orange;font-weight:bold;}</style>")
    html_content.append("</head><body>")
    html_content.append("<h1>Debug Visualization Results</h1>")
    html_content.append("<table border='1'><tr><th>ID</th><th>POV</th><th>3rd</th><th>Hand Visibility</th><th>Wholebody 3D</th></tr>")

    for idx in tqdm(selected_indices):
        item = data_list[idx]
        
        # Paths
        pov_rel = item['pov_img_path']
        third_rel = item['3rd_img_path']
        
        pov_path = resolve_image_path(args.pov_img_dir, pov_rel)
        third_path = resolve_image_path(args.third_img_dir, third_rel)
        
        # Create sample folder
        base_name = os.path.splitext(os.path.basename(pov_rel))[0]
        sample_folder_name = f"{idx}_{base_name}"
        sample_dir = os.path.join(args.output_dir, sample_folder_name)
        os.makedirs(sample_dir, exist_ok=True)

        # 1. 3D Wholebody Visualization (HTML)
        joints_3d = item.get('wholebody_local_joints')
        if joints_3d is not None:
             visualize_3d_joints_interactive(joints_3d, f"Wholebody 3D Joints (Sample {idx})", os.path.join(sample_dir, "wholebody_3d.html"))

        # 2. 2D Projections
        pov_vis_rel = None
        third_vis_rel = None
        
        if pov_path and os.path.exists(pov_path):
            pov_img = cv2.imread(pov_path)
            if pov_img is not None:
                # Draw joints
                joints_2d_ego = item.get('joints_2d_ego')
                vis_pov = draw_joints_2d(pov_img, joints_2d_ego, color=(0, 255, 255))
                
                # Draw bboxes
                bbox_ego_left = item.get('bbox_ego_left_hand')
                vis_pov = draw_bbox(vis_pov, bbox_ego_left, color=(0, 255, 0), label="L_Hand")
                
                bbox_ego_right = item.get('bbox_ego_right_hand')
                vis_pov = draw_bbox(vis_pov, bbox_ego_right, color=(0, 0, 255), label="R_Hand")
                
                cv2.imwrite(os.path.join(sample_dir, "pov_vis.jpg"), vis_pov)
                pov_vis_rel = os.path.join(sample_folder_name, "pov_vis.jpg")
                
                # Crops
                crop_l = crop_bbox(pov_img, bbox_ego_left)
                if crop_l is not None: cv2.imwrite(os.path.join(sample_dir, "pov_crop_l_hand.jpg"), crop_l)
                
                crop_r = crop_bbox(pov_img, bbox_ego_right)
                if crop_r is not None: cv2.imwrite(os.path.join(sample_dir, "pov_crop_r_hand.jpg"), crop_r)
        else:
             # print(f"POV img not found: {pov_rel}")
             pass
        
        if third_path and os.path.exists(third_path):
            third_img = cv2.imread(third_path)
            if third_img is not None:
                # Draw joints
                joints_2d_3rd = item.get('joints_2d_3rd')
                vis_3rd = draw_joints_2d(third_img, joints_2d_3rd, color=(0, 0, 255))
                
                # Draw bboxes
                bbox_3rd_left = item.get('left_hand_bbox')
                vis_3rd = draw_bbox(vis_3rd, bbox_3rd_left, color=(0, 255, 0), label="L_Hand")
                
                bbox_3rd_right = item.get('right_hand_bbox')
                vis_3rd = draw_bbox(vis_3rd, bbox_3rd_right, color=(0, 0, 255), label="R_Hand")
                
                # Draw person bbox
                bbox_person = item.get('bbox_3rd')
                vis_3rd = draw_bbox(vis_3rd, bbox_person, color=(255, 0, 0), label="Person")

                cv2.imwrite(os.path.join(sample_dir, "3rd_vis.jpg"), vis_3rd)
                third_vis_rel = os.path.join(sample_folder_name, "3rd_vis.jpg")
                
                # Crops
                crop_l = crop_bbox(third_img, bbox_3rd_left)
                if crop_l is not None: cv2.imwrite(os.path.join(sample_dir, "3rd_crop_l_hand.jpg"), crop_l)
                
                crop_r = crop_bbox(third_img, bbox_3rd_right)
                if crop_r is not None: cv2.imwrite(os.path.join(sample_dir, "3rd_crop_r_hand.jpg"), crop_r)
        else:
             # print(f"3rd img not found: {third_rel}")
             pass

        # Add to HTML
        html_content.append(f"<tr>")
        html_content.append(f"<td>{idx}<br>{base_name}</td>")
        
        if pov_vis_rel:
            html_content.append(f"<td><img src='{pov_vis_rel}' width='300'><br>Ego View</td>")
        else:
            html_content.append(f"<td>Missing POV<br>{pov_rel}</td>")
            
        if third_vis_rel:
            html_content.append(f"<td><img src='{third_vis_rel}' width='300'><br>3rd View</td>")
        else:
            html_content.append(f"<td>Missing 3rd<br>{third_rel}</td>")
        
        # ⭐⭐ Hand Visibility Information ⭐⭐
        vis_info = []
        
        # 3rd View Visibility
        vis_3rd_left = item.get('left_hand_visibility_3rd', 0.0)
        vis_3rd_right = item.get('right_hand_visibility_3rd', 0.0)
        
        # Ego View Visibility
        vis_ego_left = item.get('left_hand_visibility_ego', 0.0)
        vis_ego_right = item.get('right_hand_visibility_ego', 0.0)
        
        # Helper function for color class
        def vis_class(val):
            if val >= 0.7:
                return 'vis-high'
            elif val >= 0.3:
                return 'vis-med'
            else:
                return 'vis-low'
        
        vis_info.append(f"<b>3rd View:</b><br>")
        vis_info.append(f"Left: <span class='{vis_class(vis_3rd_left)}'>{vis_3rd_left:.2f}</span><br>")
        vis_info.append(f"Right: <span class='{vis_class(vis_3rd_right)}'>{vis_3rd_right:.2f}</span><br><br>")
        
        vis_info.append(f"<b>Ego View:</b><br>")
        vis_info.append(f"Left: <span class='{vis_class(vis_ego_left)}'>{vis_ego_left:.2f}</span><br>")
        vis_info.append(f"Right: <span class='{vis_class(vis_ego_right)}'>{vis_ego_right:.2f}</span>")
        
        html_content.append(f"<td style='text-align:left;'>{''.join(vis_info)}</td>")
            
        html_content.append(f"<td><a href='{os.path.join(sample_folder_name, 'wholebody_3d.html')}' target='_blank'>View 3D</a></td>")
        html_content.append(f"</tr>")

    html_content.append("</table></body></html>")
    
    with open(os.path.join(args.output_dir, "index.html"), "w") as f:
        f.write("\n".join(html_content))

    print(f"Done. Check {args.output_dir}/index.html")

if __name__ == "__main__":
    main()
