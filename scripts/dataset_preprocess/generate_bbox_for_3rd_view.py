#!/usr/bin/env python3
"""
Simple script to generate bounding boxes for person detection in 3rd view images in BEDLAM dataset.
This script is designed to be standalone (mostly) and efficient, using batch processing.

Usage:
    python generate_bbox_for_3rd_view.py \
        --third_img_dir /path/to/images \
        --output_pkl /path/to/output.pkl \
        --det_config /path/to/config.py \
        --det_checkpoint /path/to/checkpoint.pth
"""

import os
import sys
import argparse
import numpy as np
import cv2
import pickle
import glob
from tqdm import tqdm
from pathlib import Path
import torch

def init_mmdet_detector(det_config=None, det_checkpoint=None, device='cuda'):
    """
    Initialize MMDetection detector.
    """
    try:
        from mmdet.apis import init_detector
        import mmcv  # Used for loading and modifying config
    except ImportError:
        print("❌ Error: mmdet not installed. Install with: pip install mmdet")
        sys.exit(1)
    
    # Check if files exist
    if not os.path.exists(det_config):
        print(f"❌ Error: Config file not found: {det_config}")
        sys.exit(1)
        
    if not os.path.exists(det_checkpoint):
        print(f"❌ Error: Checkpoint file not found: {det_checkpoint}")
        sys.exit(1)
    
    print(f"   Loading detector config: {os.path.basename(det_config)}")
    
    # 🔧 Load config and apply compatibility patches (for mmdet 2.x)
    # Keep behavior aligned with the main preprocessing script.
    config = mmcv.Config.fromfile(det_config)
    
    # Patch 1: Resolve test_cfg conflict (if both root and model have test_cfg)
    if config.get('test_cfg') is not None and config.model.get('test_cfg') is not None:
        config.model.test_cfg = config.test_cfg
        config.test_cfg = None
        print("✅ test_cfg conflict fixed for mmdet 2.x!")
    
    # Patch 2: Remove data_preprocessor if present (mmdet 2.x compat)
    if hasattr(config.model, 'data_preprocessor'):
        del config.model.data_preprocessor
    
    # Patch 3: Ensure data.test.pipeline exists
    if config.get('data') is None:
        config.data = mmcv.ConfigDict()
    if config.data.get('test') is None:
        config.data.test = mmcv.ConfigDict()
    if not config.data.test.get('pipeline'):
        config.data.test.pipeline = [
            mmcv.ConfigDict(type='LoadImageFromFile'),
            mmcv.ConfigDict(type='MultiScaleFlipAug',
                 img_scale=(1333, 800),
                 flip=False,
                 transforms=[
                     mmcv.ConfigDict(type='Resize', keep_ratio=True),
                     mmcv.ConfigDict(type='RandomFlip'),
                     mmcv.ConfigDict(type='Normalize', mean=[123.675, 116.28, 103.53], 
                          std=[58.395, 57.12, 57.375], to_rgb=True),
                     mmcv.ConfigDict(type='Pad', size_divisor=32),
                     mmcv.ConfigDict(type='ImageToTensor', keys=['img']),
                     mmcv.ConfigDict(type='Collect', keys=['img']),
                 ])
        ]
    
    print(f"   Loading detector checkpoint: {os.path.basename(det_checkpoint)}")
    model = init_detector(config, det_checkpoint, device=device)
    
    # Debug config and model
    try:
        import mmdet
        print(f"   MMDet Version: {mmdet.__version__}")
        print(f"   Model Classes: {model.CLASSES}")
        if hasattr(model, 'roi_head') and hasattr(model.roi_head, 'bbox_head'):
            print(f"   Num Classes: {model.roi_head.bbox_head.num_classes}")
    except Exception as e:
        print(f"   Debug info failed: {e}")
        
    return model, config

def detect_person_bbox_batch(detector, img_paths, conf_thr=0.5, device='cuda', detector_config=None):
    """
    Batch detection of person bounding boxes (GPU accelerated).
    """
    try:
        from mmdet.apis import inference_detector
    except ImportError:
        return [None] * len(img_paths)
    
    # Read images
    imgs = []
    valid_indices = []
    
    # Pre-allocate result list
    bboxes = [None] * len(img_paths)
    
    for idx, img_path in enumerate(img_paths):
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is not None:
            imgs.append(img)
            valid_indices.append(idx)
    
    if len(imgs) == 0:
        print("⚠️  Batch has 0 valid images")
        return bboxes
    
    # Batch inference (use loaded images; aligned with main preprocessing script)
    results = inference_detector(detector, imgs)
    
    # Process results
    for i, result in enumerate(results):
        original_idx = valid_indices[i]
        
        # Debug first item
        # if i == 0:
        #    print(f"Debug result type: {type(result)}")
        
        # MMDet 3.x
        if hasattr(result, 'pred_instances'):
            pred_instances = result.pred_instances
            labels = pred_instances.labels.cpu().numpy()
            scores = pred_instances.scores.cpu().numpy()
            bboxes_raw = pred_instances.bboxes.cpu().numpy()
            
            # Filter person (class 0)
            person_mask = labels == 0
            if not person_mask.any():
                # print(f"No person class found in batch item {i}")
                continue
            
            person_bboxes = bboxes_raw[person_mask]
            person_scores = scores[person_mask]
            
            # Filter by confidence
            conf_mask = person_scores >= conf_thr
            if not conf_mask.any():
                # print(f"No high confidence person found (max score: {person_scores.max() if len(person_scores)>0 else 0})")
                continue
            
            person_bboxes = person_bboxes[conf_mask]
            person_scores = person_scores[conf_mask]
            
            best_idx = np.argmax(person_scores)
            bbox = np.concatenate([person_bboxes[best_idx], [person_scores[best_idx]]])
            bboxes[original_idx] = bbox
            
        else:
            # MMDet 2.x
            # Typical output for Faster R-CNN is a list of length num_classes (e.g., 80),
            # where bbox_result[0] is an (N, 5) ndarray for 'person'.
            bbox_result = result
            if isinstance(bbox_result, tuple):
                # Format: (bbox_result_per_class, segm_result_per_class)
                bbox_result = bbox_result[0]

            if isinstance(bbox_result, (list, tuple)) and len(bbox_result) > 0:
                person_bboxes = bbox_result[0]
            elif isinstance(bbox_result, np.ndarray):
                # Some callers may already provide the class-0 array
                person_bboxes = bbox_result
            else:
                continue

            if person_bboxes is None or len(person_bboxes) == 0:
                continue

            valid_bboxes = person_bboxes[person_bboxes[:, 4] >= conf_thr]
            if len(valid_bboxes) == 0:
                continue

            best_idx = int(np.argmax(valid_bboxes[:, 4]))
            bbox = valid_bboxes[best_idx]
            bboxes[original_idx] = bbox
                
    return bboxes

def xyxy_to_xywh(bbox_xyxy):
    """Convert [x1, y1, x2, y2, score] or [x1, y1, x2, y2] to [x, y, w, h]"""
    x1, y1, x2, y2 = bbox_xyxy[0], bbox_xyxy[1], bbox_xyxy[2], bbox_xyxy[3]
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)

def sanitize_bbox(bbox, img_width, img_height):
    """Ensure bbox is within image boundaries."""
    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    
    x1 = np.max((0, x))
    y1 = np.max((0, y))
    x2 = np.min((img_width - 1, x1 + np.max((0, w - 1))))
    y2 = np.min((img_height - 1, y1 + np.max((0, h - 1))))
    
    if w <= 0 or h <= 0 or x2 < x1 or y2 < y1:
        return None
    
    bbox[0] = x1
    bbox[1] = y1
    bbox[2] = x2 - x1
    bbox[3] = y2 - y1
    return bbox

def process_bbox(bbox, img_width, img_height, ratio=1.2, aspect_ratio=0.75):
    """
    Process bbox: sanitize, fix aspect ratio, and expand.
    Default aspect_ratio 0.75 (3:4), e.g., 192x256.
    """
    # 1. Sanitize
    bbox = sanitize_bbox(bbox.copy(), img_width, img_height)
    if bbox is None:
        return None
    
    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    c_x = x + w / 2.
    c_y = y + h / 2.
    
    # 2. Aspect Ratio
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
        
    # 3. Expand
    bbox[2] = w * ratio
    bbox[3] = h * ratio
    bbox[0] = c_x - bbox[2] / 2.
    bbox[1] = c_y - bbox[3] / 2.
    
    return bbox

def compute_iou(bbox1, bbox2):
    """Compute IoU between two bboxes [x, y, w, h]"""
    if bbox1 is None or bbox2 is None:
        return 0.0
        
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    
    # Convert to xyxy
    b1_x1, b1_y1, b1_x2, b1_y2 = x1, y1, x1+w1, y1+h1
    b2_x1, b2_y1, b2_x2, b2_y2 = x2, y2, x2+w2, y2+h2
    
    # Intersection
    xi1 = max(b1_x1, b2_x1)
    yi1 = max(b1_y1, b2_y1)
    xi2 = min(b1_x2, b2_x2)
    yi2 = min(b1_y2, b2_y2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Union
    b1_area = w1 * h1
    b2_area = w2 * h2
    union_area = b1_area + b2_area - inter_area
    
    if union_area <= 0: return 0.0
    return inter_area / union_area

def main():
    parser = argparse.ArgumentParser(description='Generate bbox for 3rd view images in BEDLAM')
    parser.add_argument('--third_img_dir', type=str, required=True, help='Directory containing 3rd view images')
    parser.add_argument('--image_list', type=str, default=None,
                        help='Optional txt file listing exact images to process (one path per line). If set, ignores directory scanning.')
    parser.add_argument('--output_pkl', type=str, required=True, help='Output PKL file to save bboxes')
    parser.add_argument('--det_config', type=str, required=True, help='MMDet config')
    parser.add_argument('--det_checkpoint', type=str, required=True, help='MMDet checkpoint')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size detection')
    parser.add_argument('--conf_thr', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--bbox_ratio', type=float, default=1.2, help='Expansion ratio (default 1.5)')
    parser.add_argument('--visualize', action='store_true', help='Visualize bboxes')
    parser.add_argument('--vis_output_dir', type=str, default='vis_bbox_check', help='Visualization output dir')
    parser.add_argument('--recursive', action='store_true', help='Search images recursively')
    parser.add_argument('--max_images', type=int, default=None, help='Max images to process (for debugging)')
    parser.add_argument('--compare_pkl', type=str, default=None, help='Path to existing PKL to compare results with')
    
    args = parser.parse_args()
    
    # Load reference PKL if provided
    ref_bbox_map = {}
    if args.compare_pkl:
        print(f"📖 Loading reference PKL: {args.compare_pkl}")
        try:
            with open(args.compare_pkl, 'rb') as f:
                ref_data = pickle.load(f)
            
            if isinstance(ref_data, dict) and 'data_list' in ref_data:
                # Standard BEDLAM format
                count = 0
                for item in ref_data['data_list']:
                    if '3rd_img_path' in item and 'bbox_3rd' in item:
                        fname = os.path.basename(item['3rd_img_path'])
                        ref_bbox_map[fname] = item['bbox_3rd']
                        count += 1
                print(f"✅ Loaded {count} reference bboxes from data_list.")
            elif isinstance(ref_data, dict):
                # Simple dict format
                count = 0
                for k, v in ref_data.items():
                    fname = os.path.basename(k)
                    if isinstance(v, dict) and 'bbox' in v:
                         ref_bbox_map[fname] = v['bbox']
                         count += 1
                    elif isinstance(v, (list, np.ndarray)) and len(v) == 4:
                         ref_bbox_map[fname] = v
                         count += 1
                print(f"✅ Loaded {count} reference bboxes from dict.")
                
        except Exception as e:
            print(f"⚠️  Failed to load reference PKL: {e}")

    # 1. Collect images
    if args.image_list:
        print(f"🔎 Loading image list from {args.image_list}...")
        with open(args.image_list, 'r') as f:
            img_paths = [ln.strip() for ln in f if ln.strip()]
        print(f"✅ Loaded {len(img_paths)} image paths.")
    else:
        print(f"🔎 Scanning images in {args.third_img_dir}...")
        exts = ['*.png', '*.jpg', '*.jpeg']
        img_paths = []
        for ext in exts:
            if args.recursive:
                img_paths.extend(glob.glob(os.path.join(args.third_img_dir, '**', ext), recursive=True))
            else:
                img_paths.extend(glob.glob(os.path.join(args.third_img_dir, ext)))
                
        img_paths = sorted(img_paths)
        if args.max_images:
            img_paths = img_paths[:args.max_images]
            print(f"⚠️  Limiting to {args.max_images} images for debugging.")
        print(f"✅ Found {len(img_paths)} images.")
    
    if len(img_paths) == 0:
        print("❌ No images found. Exiting.")
        sys.exit(0)
        
    # 2. Init Detector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚙️  Initializing detector on {device}...")
    model, config = init_mmdet_detector(args.det_config, args.det_checkpoint, device)
    
    # 3. Processing Loop
    results = {}
    
    if args.visualize:
        os.makedirs(args.vis_output_dir, exist_ok=True)
    
    print(f"🚀 Starting detection (batch_size={args.batch_size})...")
    
    for i in tqdm(range(0, len(img_paths), args.batch_size)):
        batch_paths = img_paths[i : i + args.batch_size]
        
        # Batch Detect
        batch_bboxes_raw = detect_person_bbox_batch(model, batch_paths, conf_thr=args.conf_thr, device=device, detector_config=config)
        
        for j, raw_bbox in enumerate(batch_bboxes_raw):
            img_path = batch_paths[j]
            # Use relative path as key when possible; fall back to basename.
            try:
                rel_path = os.path.relpath(img_path, args.third_img_dir)
            except Exception:
                rel_path = os.path.basename(img_path)
            
            # We need image dims for processing + consistent fallback behavior.
            img = cv2.imread(img_path)
            if img is None:
                tqdm.write(f"❌ Failed to read image: {img_path}")
                results[rel_path] = None
                continue
            h, w = img.shape[:2]

            if raw_bbox is None:
                # Align with preprocess script: use full-image raw bbox and a safe processed fallback.
                tqdm.write(f"❌ No detection for {os.path.basename(img_path)} (fallback to full image)")
                raw_bbox = np.array([0, 0, w, h, 0.0], dtype=np.float32)
            
            # Process bbox
            # We need image dims. Since we read it inside detection, we need to read it again or change logic.
            # Reading again is slow but simplest without refactoring detection function heavily.
            # To optimize, cache dims? Or trust detector?
            # Let's just read it quickly. `cv2.imread` caches in OS buffers usually.
            # Actually, we can get shape if we modify detect batch, but for now keep it simple.
            
            bbox_xywh = xyxy_to_xywh(raw_bbox)
            bbox_processed = process_bbox(bbox_xywh, w, h, ratio=args.bbox_ratio)

            if bbox_processed is None:
                # Align with preprocess script: 10% margin box.
                margin = 0.1
                bbox_processed = np.array([
                    w * margin,
                    h * margin,
                    w * (1 - 2 * margin),
                    h * (1 - 2 * margin)
                ], dtype=np.float32)
            
            # Compare with reference
            ref_bbox = None
            iou = 0.0
            if ref_bbox_map:
                fname = os.path.basename(img_path)
                if fname in ref_bbox_map:
                    ref_bbox = ref_bbox_map[fname]
                    if bbox_processed is not None and ref_bbox is not None:
                         iou = compute_iou(bbox_processed, ref_bbox)
                         tqdm.write(f"   Matches Ref IoU: {iou:.4f} | {os.path.basename(img_path)}")
                else:
                    tqdm.write(f"⚠️  Ref bbox not found for {fname}")
            
            # Store result
            results[rel_path] = {
                'bbox': bbox_processed, # Processed [x,y,w,h]
                'bbox_raw': raw_bbox,   # Raw [x1,y1,x2,y2,score]
                'img_shape': (w, h),
                'iou_with_ref': iou if ref_bbox is not None else None
            }
            
            # Visualize (sample 100 images or if requested)
            if args.visualize and i < 100: # Limit visualization count
                vis_img = img.copy()
                
                # Draw Raw
                rx1, ry1, rx2, ry2 = raw_bbox[:4].astype(int)
                cv2.rectangle(vis_img, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
                
                # Draw Processed (Green)
                if bbox_processed is not None:
                    px, py, pw, ph = bbox_processed
                    px1, py1 = int(px), int(py)
                    px2, py2 = int(px + pw), int(py + ph)
                    cv2.rectangle(vis_img, (px1, py1), (px2, py2), (0, 255, 0), 2)
                
                # Draw Reference (Cyan)
                if ref_bbox is not None:
                    rfx, rfy, rfw, rfh = ref_bbox
                    rfx1, rfy1 = int(rfx), int(rfy)
                    rfx2, rfy2 = int(rfx + rfw), int(rfy + rfh)
                    cv2.rectangle(vis_img, (rfx1, rfy1), (rfx2, rfy2), (255, 255, 0), 2)
                    cv2.putText(vis_img, f"IoU: {iou:.2f}", (rfx1, rfy1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                vis_save_path = os.path.join(args.vis_output_dir, os.path.basename(img_path))
                cv2.imwrite(vis_save_path, vis_img)

    # 4. Save Output
    os.makedirs(os.path.dirname(args.output_pkl), exist_ok=True)
    with open(args.output_pkl, 'wb') as f:
        pickle.dump(results, f)
        
    print(f"\n💾 Saved {len(results)} bbox results to {args.output_pkl}")

if __name__ == '__main__':
    main()
