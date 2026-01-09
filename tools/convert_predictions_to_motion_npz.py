import argparse
import os
import pickle
import numpy as np
import re
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='Convert predictions to SMPL-X motion NPZ')
    parser.add_argument('--pred_pkl', required=True, help='Path to val_predictions.pkl')
    parser.add_argument('--ann_pkl', help='Path to annotation PKL (source of truth for GT)')
    parser.add_argument('--gt_npz_dir', required=True, help='Directory containing GT NPZ files')
    parser.add_argument('--output_dir', required=True, help='Directory to save output NPZ files')
    return parser.parse_args()

def assemble_smplx_poses(params):
    """
    Assemble 165-dim pose vector from dictionary components.
    """
    poses = np.zeros(165, dtype=np.float32)
    
    # Global Orient (0:3)
    if 'global_orient' in params:
        val = params['global_orient']
        if val.shape == (3,):
            poses[0:3] = val
        elif val.shape == (1, 3):
            poses[0:3] = val[0]
            
    # Body Pose (3:66)
    if 'body_pose' in params:
        val = params['body_pose']
        if val.shape == (63,):
            poses[3:66] = val
        elif val.shape == (1, 63):
            poses[3:66] = val[0]
            
    # Jaw Pose (66:69)
    if 'jaw_pose' in params:
        val = params['jaw_pose']
        if val.shape == (3,):
            poses[66:69] = val
        elif val.shape == (1, 3):
            poses[66:69] = val[0]
            
    # Left Eye (69:72)
    if 'left_eye_pose' in params:
        val = params['left_eye_pose']
        if val.shape == (3,):
            poses[69:72] = val
        elif val.shape == (1, 3):
            poses[69:72] = val[0]
            
    # Right Eye (72:75)
    if 'right_eye_pose' in params:
        val = params['right_eye_pose']
        if val.shape == (3,):
            poses[72:75] = val
        elif val.shape == (1, 3):
            poses[72:75] = val[0]
            
    # Left Hand (75:120)
    if 'left_hand_pose' in params:
        val = params['left_hand_pose']
        if val.shape == (45,):
            poses[75:120] = val
        elif val.shape == (1, 45):
            poses[75:120] = val[0]
            
    # Right Hand (120:165)
    if 'right_hand_pose' in params:
        val = params['right_hand_pose']
        if val.shape == (45,):
            poses[120:165] = val
        elif val.shape == (1, 45):
            poses[120:165] = val[0]
            
    return poses

def main():
    args = parse_args()
    
    print(f"Loading predictions from {args.pred_pkl}...")
    # Load predictions
    with open(args.pred_pkl, 'rb') as f:
        predictions = pickle.load(f)
        
    # Load annotations if provided
    ann_map = {}
    if args.ann_pkl:
        print(f"Loading annotations from {args.ann_pkl}...")
        with open(args.ann_pkl, 'rb') as f:
            ann_data = pickle.load(f)
            if isinstance(ann_data, dict) and 'data_list' in ann_data:
                ann_list = ann_data['data_list']
            else:
                ann_list = ann_data
            
            for item in ann_list:
                # Map by basename of pov_img_path
                key = os.path.basename(item['pov_img_path'])
                ann_map[key] = item
    
    # Group by sequence
    seq_data = {}
    print("Grouping predictions by sequence...")
    for sample in predictions:
        if 'pov_image_file' not in sample:
            continue
            
        filename = os.path.basename(sample['pov_image_file'])
        
        # Get GT from annotation if available, else from prediction sample
        gt_params = sample.get('gt_smplx_params', {})
        if args.ann_pkl:
            if filename in ann_map:
                gt_params = ann_map[filename]['smplx_params']
            else:
                # Fallback or warning?
                pass

        # Match pattern: ..._seq_XXXXXX_frame_XXXX_...
        match = re.search(r'(.*)_frame_(\d+)_(ego|3rd|pov)\.png$', filename)
        
        if match:
            seq_name = match.group(1)
            frame_idx = int(match.group(2))
            
            core_seq_match = re.search(r'(seq_\d+)$', seq_name)
            if core_seq_match:
                gt_seq_name = core_seq_match.group(1)
            else:
                gt_seq_name = seq_name
            
            unique_seq_name = seq_name 
            
            if unique_seq_name not in seq_data:
                seq_data[unique_seq_name] = {'frames': [], 'gt_seq_name': gt_seq_name}
            
            seq_data[unique_seq_name]['frames'].append({
                'frame_idx': frame_idx,
                'pred': sample.get('pred_smplx_params', {}),
                'gt': gt_params
            })
        else:
            pass
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    total_sequences = len(seq_data)
    print(f"Found {total_sequences} sequences.")
    
    # Statistics counters
    stats = {
        'total': total_sequences,
        'processed': 0,
        'no_start_frame': 0,
        'truncated_discontinuous': 0,
        'too_short': 0,
        'missing_gt_file': 0,
        'gt_load_error': 0,
        'missing_gt_params': 0
    }
    
    # Detailed logs
    logs = {
        'no_start_frame': [],
        'truncated_discontinuous': [],
        'too_short': [],
        'missing_gt_file': [],
        'gt_load_error': [],
        'missing_gt_params': []
    }

    for unique_seq_name, seq_info in tqdm(seq_data.items(), desc="Processing sequences"):
        frames = seq_info['frames']
        gt_seq_name = seq_info['gt_seq_name']
        
        # Sort frames by index
        frames.sort(key=lambda x: x['frame_idx'])
        
        # 1. Check start frame (Must start at 0)
        if not frames or frames[0]['frame_idx'] != 0:
            stats['no_start_frame'] += 1
            logs['no_start_frame'].append(f"{unique_seq_name}: Starts at {frames[0]['frame_idx'] if frames else 'Empty'}")
            continue

        # 2. Find continuous segment starting from 0
        valid_frames = [frames[0]]
        truncated = False
        for i in range(1, len(frames)):
            if frames[i]['frame_idx'] == frames[i-1]['frame_idx'] + 1:
                valid_frames.append(frames[i])
            else:
                truncated = True
                break
        
        if truncated:
            stats['truncated_discontinuous'] += 1
            logs['truncated_discontinuous'].append(f"{unique_seq_name}: Orig {len(frames)} -> Kept {len(valid_frames)}")
        
        frames = valid_frames

        # 3. Check min length
        if len(frames) < 10:
            stats['too_short'] += 1
            logs['too_short'].append(f"{unique_seq_name}: Length {len(frames)} < 10")
            continue
        
        # 4. Load Original GT NPZ (For Metadata and other keys)
        gt_path = os.path.join(args.gt_npz_dir, f"{gt_seq_name}.npz")
        if not os.path.exists(gt_path):
            stats['missing_gt_file'] += 1
            logs['missing_gt_file'].append(f"{unique_seq_name}")
            continue
            
        try:
            gt_data_orig = np.load(gt_path, allow_pickle=True)
            template_data = dict(gt_data_orig)
        except Exception as e:
            stats['gt_load_error'] += 1
            logs['gt_load_error'].append(f"{unique_seq_name}: {str(e)}")
            continue
            
        num_orig_frames = template_data['poses'].shape[0]
        
        # Calculate indices to keep from original GT
        # Note: Preprocessing script uses gt_frame_id = frame_id + 1
        gt_indices = []
        valid_frames_final = []
        
        for f in frames:
            gt_idx = f['frame_idx'] + 1
            if gt_idx < num_orig_frames:
                gt_indices.append(gt_idx)
                valid_frames_final.append(f)
            else:
                # Out of bounds of original GT
                pass
        
        frames = valid_frames_final
        if len(frames) < 10:
             stats['too_short'] += 1
             logs['too_short'].append(f"{unique_seq_name}: After GT bound check {len(frames)} < 10")
             continue

        # 5. Construct Arrays from PKL Data
        num_frames = len(frames)
        
        poses_gt = np.zeros((num_frames, 165), dtype=np.float32)
        trans_gt = np.zeros((num_frames, 3), dtype=np.float32)
        
        poses_pred = np.zeros((num_frames, 165), dtype=np.float32)
        trans_pred = np.zeros((num_frames, 3), dtype=np.float32)
        
        # Get betas from first frame's GT
        betas = None
        if 'betas' in frames[0]['gt']:
             betas = frames[0]['gt']['betas']
        elif 'betas' in template_data:
             betas = template_data['betas']
        
        missing_gt_params = False
        
        for i in range(num_frames):
            frame_data = frames[i]
            gt_params = frame_data['gt']
            pred_params = frame_data['pred']
            
            # Check if GT params exist
            if not gt_params:
                missing_gt_params = True
                break
                
            # --- Assemble GT ---
            poses_gt[i] = assemble_smplx_poses(gt_params)
            
            if 'transl' in gt_params:
                val = gt_params['transl']
                if val.shape == (3,):
                    trans_gt[i] = val
                elif val.shape == (1, 3):
                    trans_gt[i] = val[0]
            
            # --- Assemble Pred ---
            # Initialize with GT (to fill missing parts)
            poses_pred[i] = poses_gt[i].copy()
            trans_pred[i] = trans_gt[i].copy() # Use GT trans for pred as requested
            
            # Overwrite with Pred
            # Global Orient
            if 'global_orient' in pred_params:
                val = pred_params['global_orient']
                if val.shape == (3,): poses_pred[i, 0:3] = val
                elif val.shape == (1, 3): poses_pred[i, 0:3] = val[0]
            
            # Body Pose
            if 'body_pose' in pred_params:
                val = pred_params['body_pose']
                if val.shape == (63,): poses_pred[i, 3:66] = val
                elif val.shape == (1, 63): poses_pred[i, 3:66] = val[0]
                
            # Left Hand
            if 'left_hand_pose' in pred_params:
                val = pred_params['left_hand_pose']
                if val.shape == (45,): poses_pred[i, 75:120] = val
                elif val.shape == (1, 45): poses_pred[i, 75:120] = val[0]
                
            # Right Hand
            if 'right_hand_pose' in pred_params:
                val = pred_params['right_hand_pose']
                if val.shape == (45,): poses_pred[i, 120:165] = val
                elif val.shape == (1, 45): poses_pred[i, 120:165] = val[0]

        if missing_gt_params:
            stats['missing_gt_params'] += 1
            logs['missing_gt_params'].append(f"{unique_seq_name}")
            continue

        # 6. Save NPZ Files
        
        def create_output_dict(base_data, new_poses, new_trans, indices):
            out_data = {}
            # Copy all keys from base_data
            for k, v in base_data.items():
                if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == num_orig_frames:
                    # Temporal array: slice it
                    out_data[k] = v[indices]
                else:
                    # Static data: copy as is
                    out_data[k] = v
            
            # Overwrite with new motion data
            out_data['poses'] = new_poses
            out_data['trans'] = new_trans
            out_data['global_ori'] = new_poses[:, 0:3]
            
            # Ensure betas is correct
            if betas is not None:
                out_data['betas'] = betas
                
            return out_data

        new_data_pred = create_output_dict(template_data, poses_pred, trans_pred, gt_indices)
        new_data_gt = create_output_dict(template_data, poses_gt, trans_gt, gt_indices)
             
        output_path_pred = os.path.join(args.output_dir, f"{unique_seq_name}_pred.npz")
        np.savez(output_path_pred, **new_data_pred)

        output_path_gt = os.path.join(args.output_dir, f"{unique_seq_name}_gt.npz")
        np.savez(output_path_gt, **new_data_gt)
        
        stats['processed'] += 1
        
    # Generate Report
    report_path = os.path.join(args.output_dir, "conversion_report.txt")
    with open(report_path, "w") as f:
        f.write("Conversion Report (v4: Full Format Preservation)\n============================================\n\n")
        f.write(f"Total Sequences Found: {stats['total']}\n")
        f.write(f"Successfully Processed: {stats['processed']} ({stats['processed']/stats['total']*100:.1f}%)\n")
        f.write(f"No Start Frame (Skipped): {stats['no_start_frame']} ({stats['no_start_frame']/stats['total']*100:.1f}%)\n")
        f.write(f"Truncated Discontinuous (Processed): {stats['truncated_discontinuous']} ({stats['truncated_discontinuous']/stats['total']*100:.1f}%)\n")
        f.write(f"Too Short (<10) (Skipped): {stats['too_short']} ({stats['too_short']/stats['total']*100:.1f}%)\n")
        f.write(f"Missing GT File (Skipped): {stats['missing_gt_file']}\n")
        f.write(f"GT Load Error (Skipped): {stats['gt_load_error']}\n")
        f.write(f"Missing GT Params in PKL (Skipped): {stats['missing_gt_params']}\n\n")
        
        f.write("Detailed Logs\n-------------\n")
        
        for key in logs:
            if logs[key]:
                f.write(f"\n[{key}] ({len(logs[key])})\n")
                for item in logs[key]:
                    f.write(f"  - {item}\n")

    print(f"\nProcessing complete. Saved to {args.output_dir}")
    print(f"Report saved to {report_path}")
    print(f"Summary: Processed {stats['processed']}/{stats['total']}")

if __name__ == '__main__':
    main()
