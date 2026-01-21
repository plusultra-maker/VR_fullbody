import os
import cv2
import pickle
import random
import argparse
import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm
from pathlib import Path
import re
import csv

def get_wholebody_connections():
    """Defines connections for 55-joint model."""
    connections = []
    
    # Body (0-24)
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
    l_wrist = 20
    l_start = 25
    for i in range(5):
        base = l_start + i*3
        connections.append((l_wrist, base))
        connections.append((base, base+1))
        connections.append((base+1, base+2))

    r_wrist = 21
    r_start = 40
    for i in range(5):
        base = r_start + i*3
        connections.append((r_wrist, base))
        connections.append((base, base+1))
        connections.append((base+1, base+2))

    return connections

def visualize_3d_joints_interactive(joints_3d, title, output_html):
    if joints_3d is None: return

    x = joints_3d[:, 0]
    y = joints_3d[:, 1]
    z = joints_3d[:, 2]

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

    range_val = np.ptp(x) / 2.0
    range_val = max(range_val, np.ptp(y) / 2.0)
    range_val = max(range_val, np.ptp(z) / 2.0)
    range_val = max(range_val, 0.1)

    mid_x, mid_y, mid_z = np.mean(x), np.mean(y), np.mean(z)

    layout = go.Layout(
        title=title,
        scene=dict(
            xaxis=dict(range=[mid_x - range_val, mid_x + range_val], title='X'),
            yaxis=dict(range=[mid_y - range_val, mid_y + range_val], title='Y'),
            zaxis=dict(range=[mid_z - range_val, mid_z + range_val], title='Z'),
            aspectmode='cube'
        ),
        width=800, height=600,
    )

    fig = go.Figure(data=[edge_trace, node_trace], layout=layout)
    fig.write_html(output_html)

def draw_joints_2d(img, joints_2d, color=(0, 0, 255)):
    if joints_2d is None: return img
    vis = img.copy()
    for pt in joints_2d:
        if pt[0] > 0 and pt[1] > 0:
             cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, color, -1)
    return vis

def draw_bbox(img, bbox, color=(0, 255, 0), label=None):
    if bbox is None: return img
    vis = img.copy()
    x, y, w, h = map(int, bbox[:4])
    cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
    if label:
        cv2.putText(vis, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return vis

def crop_bbox(img, bbox):
    if bbox is None or img is None: return None
    x, y, w, h = map(int, bbox[:4])
    H, W = img.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x+w), min(H, y+h)
    if x1 >= x2 or y1 >= y2: return None
    return img[y1:y2, x1:x2]

def resolve_image_path(base_dir, relative_path):
    path1 = os.path.join(base_dir, relative_path)
    if os.path.exists(path1): return path1
    if 'seq_' in relative_path:
        parts = relative_path.split('seq_', 1)
        if len(parts) > 1:
            suffix = 'seq_' + parts[1]
            path2 = os.path.join(base_dir, suffix)
            if os.path.exists(path2): return path2
    return None

# --- New Parsing Logic ---

def parse_csv_render_params(csv_path):
    params = {}
    if not os.path.exists(csv_path):
        print(f"Warning: CSV not found: {csv_path}")
        return params
        
    print(f"Parsing CSV: {csv_path}")
    
    current_sequence = None
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Columns: Index,Type,Body,X,Y,Z,Yaw,Pitch,Roll,Comment
            
            row_type = row.get('Type', '')
            
            if row_type == 'Group':
                comment = row.get('Comment', '')
                # Extract sequence_name=seq_002385
                match = re.search(r'sequence_name=([^;]+)', comment)
                if match:
                    raw_seq = match.group(1)
                    # Normalize to match extract_seq_frame which returns just numbers for 'seq_XXXX'
                    if raw_seq.startswith('seq_'):
                        current_sequence = raw_seq.split('seq_')[1]
                    else:
                        current_sequence = raw_seq
                else:
                    current_sequence = None
                    
            elif row_type == 'Body' and current_sequence is not None:
                try:
                    # Note: Preprocess script divides by 100.0 to convert cm to m
                    x = float(row.get('X', 0.0)) / 100.0
                    y = float(row.get('Y', 0.0)) / 100.0
                    yaw = float(row.get('Yaw', 0.0))
                    
                    params[current_sequence] = {'init_pos': (x, y), 'init_yaw': yaw}
                    
                    # Reset
                    current_sequence = None
                except ValueError:
                    current_sequence = None
                    pass
    
    print(f"Parsed {len(params)} sequences from CSV.")
    return params

def extract_seq_frame(text):
    # Pattern: seq_(\d+)_frame_(\d+)
    match = re.search(r'seq_(\d+)', text)
    seq = match.group(1) if match else None
    
    match = re.search(r'frame_(\d+)', text)
    frame = match.group(1) if match else None
    
    return seq, frame

def parse_eval_list(txt_path):
    targets = []
    print(f"Parsing Eval List: {txt_path}")
    if not os.path.exists(txt_path):
         print("Eval list not found.")
         return targets
         
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            
            # Simple keyword check to create section headers if needed, 
            # but for now we just process every line that looks like a sample ID
            seq, frame = extract_seq_frame(line)
            if seq and frame:
                targets.append({'seq': seq, 'frame': frame, 'source': line})
    return targets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--eval_list', required=True)
    parser.add_argument('--pov_img_dir', required=True)
    parser.add_argument('--third_img_dir', required=True)
    parser.add_argument('--output_dir', default='debug_vis_neighbors')
    parser.add_argument('--range', type=int, default=5, help="Number of neighbors on each side")
    parser.add_argument('--step', type=int, default=5, help="Frame step")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load Resources
    csv_params = parse_csv_render_params(args.csv)
    targets = parse_eval_list(args.eval_list)
    
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    
    # 2. Index Data for fast retrieval
    # Key: (seq_num_str, frame_num_str)
    # Using string to be safe with parsing
    data_map = {}
    for item in data_list:
        # Extract seq/frame from relpath if not explicitly stored
        # Usually preprocess script stores 'seq_num' in parse_filename but not in final PKL dict root
        # But image paths have it: ...seq_000000_frame_0000.png
        # Let's parse from 'pov_img_path'
        s, f_str = extract_seq_frame(item['pov_img_path'])
        if s and f_str:
            data_map[(s, f_str)] = item

    print(f"Indexed {len(data_map)} samples.")
    print(f"Found {len(targets)} target samples from eval list.")

    # 3. Process each target
    processed_keys = set()
    
    html_content = ["<html><head><title>Neighbor Analysis</title><style>td {text-align: center;} img {max-width: 300px;}</style></head><body>"]
    html_content.append("<h1>Sequence Neighbor Analysis</h1>")
    
    for target in tqdm(targets):
        seq = target['seq']
        frame_center = int(target['frame'])
        
        html_content.append(f"<h2>target: {target['source']}</h2>")
        html_content.append(f"<p>Sequence: {seq} | Center Frame: {frame_center}</p>")
        
        # Get render params
        params = csv_params.get(seq, {'init_pos': ('?', '?'), 'init_yaw': '?'})
        html_content.append(f"<p><b>CSV Init Params:</b> Pos(X,Y)=({params['init_pos'][0]}, {params['init_pos'][1]}) | Yaw={params['init_yaw']}</p>")
        
        html_content.append("<div style='overflow-x: auto;'><table border='1'><tr>")
        
        # Generate range of frames
        # e.g. -25, -20, ... 0 ... +20, +25
        frame_offsets = range(-args.range * args.step, (args.range + 1) * args.step, args.step)
        
        row_images_pov = []
        row_images_3rd = []
        row_info = []
        
        for offset in frame_offsets:
            f_num = frame_center + offset
            f_str = f"{f_num:04d}"
            
            key = (seq, f_str)
            item = data_map.get(key)
            
            info_cell = f"Frame {f_str}<br>Offset {offset}"
            img_pov_cell = "N/A"
            img_3rd_cell = "N/A"
            link_3d = ""

            if item:
                # Visualize this item
                # Unique folder for this specific frame
                folder_name = f"{seq}_{f_str}"
                sample_dir = os.path.join(args.output_dir, folder_name)
                os.makedirs(sample_dir, exist_ok=True)
                
                # Check 3D
                joints_3d = item.get('wholebody_local_joints')
                if joints_3d is not None:
                     visualize_3d_joints_interactive(joints_3d, f"3D {seq} {f_str}", os.path.join(sample_dir, "3d.html"))
                     link_3d = f"<br><a href='{folder_name}/3d.html' target='_blank'>[3D]</a>"

                # Check Images
                pov_path = resolve_image_path(args.pov_img_dir, item['pov_img_path'])
                third_path = resolve_image_path(args.third_img_dir, item['3rd_img_path'])
                
                # POV Render
                if pov_path and os.path.exists(pov_path):
                    pov_img = cv2.imread(pov_path)
                    vis_pov = draw_joints_2d(pov_img, item.get('joints_2d_ego'), (0, 255, 255))
                    vis_pov = draw_bbox(vis_pov, item.get('bbox_ego_left_hand'), (0, 255, 0)) # L
                    vis_pov = draw_bbox(vis_pov, item.get('bbox_ego_right_hand'), (0, 0, 255)) # R
                    cv2.imwrite(os.path.join(sample_dir, "pov.jpg"), vis_pov)
                    img_pov_cell = f"<img src='{folder_name}/pov.jpg'>"
                
                # 3rd Render
                if third_path and os.path.exists(third_path):
                    third_img = cv2.imread(third_path)
                    vis_3rd = draw_joints_2d(third_img, item.get('joints_2d_3rd'), (0, 0, 255))
                    vis_3rd = draw_bbox(vis_3rd, item.get('left_hand_bbox'), (0, 255, 0)) 
                    vis_3rd = draw_bbox(vis_3rd, item.get('right_hand_bbox'), (0, 0, 255))
                    vis_3rd = draw_bbox(vis_3rd, item.get('bbox_3rd'), (255, 0, 0)) # Person
                    cv2.imwrite(os.path.join(sample_dir, "3rd.jpg"), vis_3rd)
                    img_3rd_cell = f"<img src='{folder_name}/3rd.jpg'>"
            
            row_info.append(f"<td>{info_cell}{link_3d}</td>")
            row_images_pov.append(f"<td>{img_pov_cell}</td>")
            row_images_3rd.append(f"<td>{img_3rd_cell}</td>")

        # Build Table Rows for this target
        html_content.append("".join(row_info) + "</tr><tr>")
        html_content.append("".join(row_images_3rd) + "</tr><tr>") # Show 3rd view first as requested focus
        html_content.append("".join(row_images_pov))
        html_content.append("</tr></table></div><hr>")

    html_content.append("</body></html>")
    
    with open(os.path.join(args.output_dir, "index.html"), "w") as f:
        f.write("\n".join(html_content))

    print(f"Done. Check {args.output_dir}/index.html")

if __name__ == "__main__":
    main()
