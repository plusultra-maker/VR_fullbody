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
from collections import defaultdict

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

def parse_csv_animation_info(csv_path):
    """
    Parses CSV to extract:
    1. Seq ID -> Body String (e.g., '002385' -> 'female_43_us_2744_0023')
    2. Group mapping: GroupName -> List of Seq IDs
    """
    seq_to_body = {}
    group_to_seqs = defaultdict(list)
    seq_params = {}
    
    if not os.path.exists(csv_path):
        print(f"Warning: CSV not found: {csv_path}")
        return seq_to_body, group_to_seqs, seq_params
        
    print(f"Parsing CSV for Animation Info: {csv_path}")
    
    current_sequence = None
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_type = row.get('Type', '')
            
            if row_type == 'Group':
                comment = row.get('Comment', '')
                match = re.search(r'sequence_name=([^;]+)', comment)
                if match:
                    raw_seq = match.group(1)
                    if raw_seq.startswith('seq_'):
                        current_sequence = raw_seq.split('seq_')[1]
                    else:
                        current_sequence = raw_seq
                else:
                    current_sequence = None
                    
            elif row_type == 'Body' and current_sequence is not None:
                body_str = row.get('Body', '')
                if body_str:
                    seq_to_body[current_sequence] = body_str
                    
                    # Extract Group Name (remove last 4 digit suffix)
                    # e.g. female_43_us_2744_0023 -> female_43_us_2744
                    # Pattern: anything_DIGITS
                    parts = body_str.rsplit('_', 1)
                    if len(parts) > 1 and parts[1].isdigit() and len(parts[1]) == 4:
                        group_name = parts[0]
                    else:
                        group_name = body_str # Fallback
                        
                    group_to_seqs[group_name].append(current_sequence)
                    
                    # Also parse params for display
                    try:
                        x = float(row.get('X', 0.0)) / 100.0
                        y = float(row.get('Y', 0.0)) / 100.0
                        yaw = float(row.get('Yaw', 0.0))
                        seq_params[current_sequence] = {'init_pos': (x, y), 'init_yaw': yaw}
                    except:
                        pass
                
                current_sequence = None # Reset
    
    print(f"Parsed {len(seq_to_body)} sequences.")
    print(f"Found {len(group_to_seqs)} unique animation groups.")
    return seq_to_body, group_to_seqs, seq_params

def extract_seq_frame(text):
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
    parser.add_argument('--output_dir', default='debug_vis_cross_check')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load CSV Info
    seq_to_body, group_to_seqs, seq_params = parse_csv_animation_info(args.csv)
    targets = parse_eval_list(args.eval_list)
    
    # 2. Load PKL Data
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    
    # Index Data by Sequence to allow random sampling
    # Key: seq_num_str -> List of items
    seq_data_map = defaultdict(list)
    for item in data_list:
        s, f_str = extract_seq_frame(item['pov_img_path'])
        if s:
            seq_data_map[s].append(item)

    print(f"Indexed {len(seq_data_map)} sequences from PKL.")

    # 3. HTML Generation
    html_content = ["<html><head><title>Cross Check Analysis</title><style>td {text-align: center; vertical-align: top;} img {max-width: 300px;} table {border-collapse: collapse; width: 100%;} th, td {border: 1px solid black; padding: 5px;}</style></head><body>"]
    html_content.append("<h1>Sequence Character/Animation Cross-Check</h1>")
    
    processed_groups = set()

    for target in tqdm(targets):
        target_seq = target['seq']
        target_frame = target['frame']
        
        # Get Info
        body_name = seq_to_body.get(target_seq, "Unknown")
        
        # Determine Group
        parts = body_name.rsplit('_', 1)
        if len(parts) > 1 and parts[1].isdigit() and len(parts[1]) == 4:
            group_name = parts[0]
        else:
            group_name = body_name
            
        # Avoid duplicate analysis for the same group? 
        # User asked for "Check corresponding setting... then find other seqs"
        # Since multiple targets might map to same group, maybe we list them all but standard logic.
        
        html_content.append(f"<hr><h2>Target Seq: {target_seq} | Frame: {target_frame}</h2>")
        html_content.append(f"<p><b>Body/Anim:</b> {body_name} <br><b>Group:</b> {group_name}</p>")
        
        target_params = seq_params.get(target_seq, {'init_pos': ('?', '?'), 'init_yaw': '?'})
        html_content.append(f"<p><b>Target Params:</b> Pos={target_params['init_pos']} | Yaw={target_params['init_yaw']}</p>")

        # Find Siblings
        siblings = group_to_seqs.get(group_name, [])
        # Filter out self
        siblings = [s for s in siblings if s != target_seq]
        # Filter only those that exist in PKL
        siblings = [s for s in siblings if s in seq_data_map]
        
        if not siblings:
            html_content.append("<p>No valid siblings found in dataset.</p>")
            continue
            
        # Pick 2 random siblings
        selected_siblings = random.sample(siblings, min(2, len(siblings)))
        
        html_content.append(f"<p><b>Found {len(siblings)} siblings. Selected: {selected_siblings}</b></p>")
        
        # Start Table
        html_content.append("<table><tr>")
        
        # Column 1: Target Frame (Reference)
        html_content.append("<th>Target (Original Bad Case)</th>")
        
        # Columns 2+: Siblings
        for s in selected_siblings:
            html_content.append(f"<th>Sibling Seq: {s} <br> {seq_to_body.get(s, '?')}</th>")
        html_content.append("</tr><tr>")
        
        # TARGET Viz
        target_cell_content = []
        # Find the specific target item
        target_item = None
        for item in seq_data_map.get(target_seq, []):
            s, f_str = extract_seq_frame(item['pov_img_path'])
            if int(f_str) == int(target_frame):
                target_item = item
                break
        
        if target_item:
            # Visualize Target
            folder = f"{target_seq}_{target_frame}_target"
            sample_dir = os.path.join(args.output_dir, folder)
            os.makedirs(sample_dir, exist_ok=True)
            
            # 3D
            joints_3d = target_item.get('wholebody_local_joints')
            if joints_3d is not None:
                 visualize_3d_joints_interactive(joints_3d, f"Target {target_seq}", os.path.join(sample_dir, "3d.html"))
                 target_cell_content.append(f"<a href='{folder}/3d.html' target='_blank'>[3D View]</a><br>")
            
            # 3rd View
            third_path = resolve_image_path(args.third_img_dir, target_item['3rd_img_path'])
            if third_path:
                img = cv2.imread(third_path)
                if img is not None:
                    vis = draw_joints_2d(img, target_item.get('joints_2d_3rd'), (0, 0, 255))
                    vis = draw_bbox(vis, target_item.get('bbox_3rd'), (255, 0, 0))
                    cv2.imwrite(os.path.join(sample_dir, "3rd.jpg"), vis)
                    target_cell_content.append(f"<img src='{folder}/3rd.jpg'><br>3rd View")
        else:
            target_cell_content.append("Target frame not found in PKL.")
            
        html_content.append(f"<td>{''.join(target_cell_content)}</td>")
        
        # SIBLINGS Viz
        for sib_seq in selected_siblings:
            sib_cell_content = []
            
            sib_params = seq_params.get(sib_seq, {'init_pos': ('?', '?'), 'init_yaw': '?'})
            sib_cell_content.append(f"Params: Pos={sib_params['init_pos']} | Yaw={sib_params['init_yaw']}<br><hr>")
            
            # Pick 3 random frames
            sib_items = seq_data_map[sib_seq]
            if not sib_items:
                sib_cell_content.append("No items.")
            else:
                samples = random.sample(sib_items, min(3, len(sib_items)))
                # Sort by frame
                samples.sort(key=lambda x: extract_seq_frame(x['pov_img_path'])[1])
                
                for idx, item in enumerate(samples):
                    s, f_str = extract_seq_frame(item['pov_img_path'])
                    folder = f"{sib_seq}_{f_str}_sib_{idx}"
                    sample_dir = os.path.join(args.output_dir, folder)
                    os.makedirs(sample_dir, exist_ok=True)
                    
                    # 3rd View Only (to save space/time, as per user request to check projection error)
                    third_path = resolve_image_path(args.third_img_dir, item['3rd_img_path'])
                    if third_path:
                        img = cv2.imread(third_path)
                        if img is not None:
                            vis = draw_joints_2d(img, item.get('joints_2d_3rd'), (0, 0, 255))
                            vis = draw_bbox(vis, item.get('bbox_3rd'), (255, 0, 0))
                            cv2.imwrite(os.path.join(sample_dir, "3rd.jpg"), vis)
                            sib_cell_content.append(f"<b>Frame {f_str}</b><br><img src='{folder}/3rd.jpg' style='max-width: 200px;'><br>")
                            
                            # Add 3D link
                            joints_3d = item.get('wholebody_local_joints')
                            if joints_3d is not None:
                                visualize_3d_joints_interactive(joints_3d, f"Sib {sib_seq} {f_str}", os.path.join(sample_dir, "3d.html"))
                                sib_cell_content.append(f"<a href='{folder}/3d.html' target='_blank'>[3D]</a><br>")
                                
            html_content.append(f"<td>{''.join(sib_cell_content)}</td>")
            
        html_content.append("</tr></table>")

    html_content.append("</body></html>")
    
    with open(os.path.join(args.output_dir, "index.html"), "w") as f:
        f.write("\n".join(html_content))
        
    print(f"Done. Report generated at {args.output_dir}/index.html")

if __name__ == "__main__":
    main()
