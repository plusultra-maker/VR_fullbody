#!/usr/bin/env python3
"""Sample and visualize existing 3rd-view bboxes stored in BEDLAM-style PKLs.

This is meant for quick sanity-checking / qualitative comparison.

It will:
- Load a PKL with {'data_list': [...]} entries
- Randomly sample N entries that have a 3rd image path + bbox
- Resolve each image path against a provided --third_img_dir
- Save visualization images with:
  - Raw bbox (red) if present (bbox_3rd_raw)
  - Processed bbox (green) (bbox_3rd)
- Write the resolved image paths to --out_list (txt, one absolute path per line)

Example:
  python scripts/dataset_preprocess/sample_and_visualize_existing_bboxes.py \
    --pkl_path data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_0105.pkl \
    --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd \
    --out_dir data/bedlam_dual/vis_existing_bbox_samples/rp_fullseq_0105 \
    --out_list data/bedlam_dual/debug_sample_lists/rp_fullseq_0105_10.txt \
    --num_samples 10 \
    --seed 123
"""

import argparse
import os
import pickle
import random
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _resolve_img_path(third_img_dir: str, pkl_img_path: str) -> Optional[str]:
    """Try multiple ways to resolve the image path."""
    if not pkl_img_path:
        return None

    # 1) If PKL stored absolute path and it exists.
    if os.path.isabs(pkl_img_path) and os.path.exists(pkl_img_path):
        return pkl_img_path

    # 2) Join with third_img_dir using the stored relative path.
    cand = os.path.join(third_img_dir, pkl_img_path)
    if os.path.exists(cand):
        return cand

    # 3) Join with basename.
    cand = os.path.join(third_img_dir, os.path.basename(pkl_img_path))
    if os.path.exists(cand):
        return cand

    # 4) Some PKLs store names with a dataset prefix, e.g.
    #    "rp_full_seq_1000_seq_000000_frame_0000_3rd.png".
    #    Try stripping everything before the first "seq_".
    base = os.path.basename(pkl_img_path)
    if 'seq_' in base:
        stripped = base[base.find('seq_'):]
        cand = os.path.join(third_img_dir, stripped)
        if os.path.exists(cand):
            return cand

    return None


def _draw_xywh(img: np.ndarray, bbox_xywh: np.ndarray, color: Tuple[int, int, int], thickness: int = 2) -> None:
    x, y, w, h = bbox_xywh[:4].astype(float)
    x1, y1 = int(round(x)), int(round(y))
    x2, y2 = int(round(x + w)), int(round(y + h))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def _draw_xyxy(img: np.ndarray, bbox_xyxy: np.ndarray, color: Tuple[int, int, int], thickness: int = 2) -> None:
    x1, y1, x2, y2 = bbox_xyxy[:4].astype(float)
    cv2.rectangle(img, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and visualize existing 3rd-view bboxes from a BEDLAM PKL")
    parser.add_argument('--pkl_path', type=str, required=True)
    parser.add_argument('--third_img_dir', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--out_list', type=str, required=True, help='Output txt file listing resolved image paths')
    parser.add_argument('--num_samples', type=int, default=10)
    parser.add_argument('--seed', type=int, default=123)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_list), exist_ok=True)

    with open(args.pkl_path, 'rb') as f:
        data = pickle.load(f)

    if not (isinstance(data, dict) and 'data_list' in data and isinstance(data['data_list'], list)):
        raise ValueError(f"Unsupported PKL format: expected dict with 'data_list', got {type(data)}")

    items: List[Dict[str, Any]] = data['data_list']

    candidates: List[Dict[str, Any]] = []
    for item in items:
        p = item.get('3rd_img_path')
        b = item.get('bbox_3rd')
        if p is None or b is None:
            continue
        resolved = _resolve_img_path(args.third_img_dir, p)
        if resolved is None:
            continue
        candidates.append({
            'item': item,
            'img_path': resolved,
        })

    if len(candidates) == 0:
        raise RuntimeError('No valid candidates found (image path + bbox_3rd).')

    rnd = random.Random(args.seed)
    if args.num_samples > len(candidates):
        print(f"⚠️  Requested {args.num_samples} samples but only {len(candidates)} candidates. Using all.")
        chosen = candidates
    else:
        chosen = rnd.sample(candidates, args.num_samples)

    out_paths: List[str] = []

    for idx, entry in enumerate(chosen):
        item = entry['item']
        img_path = entry['img_path']

        img = cv2.imread(img_path)
        if img is None:
            continue

        vis = img.copy()

        bbox_proc = np.array(item['bbox_3rd'], dtype=np.float32)
        _draw_xywh(vis, bbox_proc, (0, 255, 0), 2)

        bbox_raw = item.get('bbox_3rd_raw', None)
        if bbox_raw is not None:
            bbox_raw = np.array(bbox_raw, dtype=np.float32)
            _draw_xyxy(vis, bbox_raw, (0, 0, 255), 2)

        # Add helpful debug text: raw vs processed sizes
        h, w = vis.shape[:2]
        text1 = f"img {w}x{h}"
        cv2.putText(vis, text1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if bbox_raw is not None:
            rw = float(bbox_raw[2] - bbox_raw[0])
            rh = float(bbox_raw[3] - bbox_raw[1])
            text2 = f"raw wh=({rw:.1f},{rh:.1f}) score={float(bbox_raw[4]) if bbox_raw.shape[0] >= 5 else 0:.2f}"
            cv2.putText(vis, text2, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        pw = float(bbox_proc[2])
        ph = float(bbox_proc[3])
        text3 = f"proc wh=({pw:.1f},{ph:.1f})"
        cv2.putText(vis, text3, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        out_name = f"{idx:02d}_{os.path.basename(img_path)}"
        cv2.imwrite(os.path.join(args.out_dir, out_name), vis)
        out_paths.append(img_path)

    with open(args.out_list, 'w') as f:
        for p in out_paths:
            f.write(p + "\n")

    print(f"✅ Wrote {len(out_paths)} visualizations to {args.out_dir}")
    print(f"✅ Wrote image list to {args.out_list}")


if __name__ == '__main__':
    main()
