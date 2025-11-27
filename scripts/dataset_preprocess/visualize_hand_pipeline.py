import os
import cv2
import numpy as np
import pickle
import random
from pathlib import Path

# ============================================================================
# Pipeline Logic Simulation (Copied from hand_transforms.py)
# ============================================================================

class CropHandImages:
    """
    Simulate CropHandImages pipeline
    """
    def __init__(self, hand_img_size=128):
        self.hand_img_size = hand_img_size
        
    def _crop_hand(self, img, bbox):
        """
        Crop hand from image.
        bbox: [x, y, w, h]
        """
        if bbox is None:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
            
        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        img_h, img_w = img.shape[:2]
        
        # Boundary check
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        
        if w <= 0 or h <= 0:
             return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
             
        crop = img[y:y+h, x:x+w]
        
        if crop.size == 0:
            return np.zeros((self.hand_img_size, self.hand_img_size, 3), dtype=np.uint8)
            
        return crop

    def __call__(self, results: dict) -> dict:
        pov_img = results['pov_img']
        third_img = results['third_img']
        
        # Ego View Hands
        results['left_hand_ego_img'] = self._crop_hand(pov_img, results.get('bbox_ego_left_hand'))
        results['right_hand_ego_img'] = self._crop_hand(pov_img, results.get('bbox_ego_right_hand'))
        
        # 3rd View Hands
        results['left_hand_third_img'] = self._crop_hand(third_img, results.get('left_hand_bbox'))
        results['right_hand_third_img'] = self._crop_hand(third_img, results.get('right_hand_bbox'))
        
        return results

class ResizeImageDualWithHand:
    """
    Simulate ResizeImageDualWithHand pipeline
    """
    def __init__(self, hand_img_size=128):
        self.hand_img_size = hand_img_size
        
    def __call__(self, results: dict) -> dict:
        # Resize Hand Images
        for key in ['left_hand_ego_img', 'right_hand_ego_img', 'left_hand_third_img', 'right_hand_third_img']:
            img = results[key]
            if img.shape[0] != self.hand_img_size or img.shape[1] != self.hand_img_size:
                img = cv2.resize(img, (self.hand_img_size, self.hand_img_size), interpolation=cv2.INTER_LINEAR)
            results[key] = img
            
        return results

# ============================================================================
# Visualization Utils
# ============================================================================

def draw_bbox(img, bbox, color=(0, 255, 0), thickness=2, label=None):
    if bbox is None:
        return img
    
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cv2.rectangle(img, (x, y), (x+w, y+h), color, thickness)
    
    if label:
        cv2.putText(img, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)
    return img

def visualize_sample(sample, pov_root, third_root, output_path, cropper, resizer):
    # 1. Load Images
    pov_path = os.path.join(pov_root, sample['pov_img_path'])
    third_path = os.path.join(third_root, sample['3rd_img_path'])
    
    if not os.path.exists(pov_path) or not os.path.exists(third_path):
        print(f"Missing image: {pov_path} or {third_path}")
        return False
        
    pov_img = cv2.imread(pov_path)
    third_img = cv2.imread(third_path)
    
    # Prepare results dict for pipeline
    results = {
        'pov_img': pov_img.copy(),
        'third_img': third_img.copy(),
        'bbox_ego_left_hand': sample.get('bbox_ego_left_hand'),
        'bbox_ego_right_hand': sample.get('bbox_ego_right_hand'),
        'left_hand_bbox': sample.get('left_hand_bbox'),
        'right_hand_bbox': sample.get('right_hand_bbox')
    }
    
    # 2. Run Pipeline (Crop -> Resize)
    results = cropper(results)
    results = resizer(results)
    
    # 3. Draw Bboxes on Original Images (for visualization)
    vis_pov = pov_img.copy()
    vis_third = third_img.copy()
    
    # Draw Ego Bboxes
    draw_bbox(vis_pov, sample.get('bbox_ego_left_hand'), (0, 0, 255), 2, "L_Hand")
    draw_bbox(vis_pov, sample.get('bbox_ego_right_hand'), (255, 0, 0), 2, "R_Hand")
    
    # Draw 3rd Bboxes
    draw_bbox(vis_third, sample.get('left_hand_bbox'), (0, 0, 255), 2, "L_Hand")
    draw_bbox(vis_third, sample.get('right_hand_bbox'), (255, 0, 0), 2, "R_Hand")
    
    # Resize originals for display (maintain aspect ratio, max height 512)
    def resize_for_vis(img, target_h=512):
        h, w = img.shape[:2]
        scale = target_h / h
        return cv2.resize(img, (int(w*scale), target_h))
        
    vis_pov = resize_for_vis(vis_pov)
    vis_third = resize_for_vis(vis_third)
    
    # 4. Create Grid
    # Top Row: Original Images (POV, 3rd)
    # Bottom Row: Cropped Hands (L_Ego, R_Ego, L_3rd, R_3rd)
    
    # Resize crops to 128x128 (they should already be, but just in case)
    crops = [
        results['left_hand_ego_img'], results['right_hand_ego_img'],
        results['left_hand_third_img'], results['right_hand_third_img']
    ]
    
    # Add labels to crops
    crop_labels = ["L_Ego", "R_Ego", "L_3rd", "R_3rd"]
    labeled_crops = []
    for crop, label in zip(crops, crop_labels):
        c = crop.copy()
        cv2.putText(c, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        labeled_crops.append(c)
        
    # Stack crops horizontally
    crops_row = np.hstack(labeled_crops)
    
    # Resize crops row to match width of top row?
    # Let's just make a canvas
    top_w = vis_pov.shape[1] + vis_third.shape[1]
    top_h = max(vis_pov.shape[0], vis_third.shape[0])
    
    canvas_w = max(top_w, crops_row.shape[1])
    canvas_h = top_h + crops_row.shape[0] + 20 # 20px padding
    
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    
    # Place Top Row
    canvas[:vis_pov.shape[0], :vis_pov.shape[1]] = vis_pov
    canvas[:vis_third.shape[0], vis_pov.shape[1]:vis_pov.shape[1]+vis_third.shape[1]] = vis_third
    
    # Place Bottom Row (Centered)
    crop_start_x = (canvas_w - crops_row.shape[1]) // 2
    crop_start_y = top_h + 10
    canvas[crop_start_y:crop_start_y+crops_row.shape[0], crop_start_x:crop_start_x+crops_row.shape[1]] = crops_row
    
    cv2.imwrite(output_path, canvas)
    print(f"Saved visualization to {output_path}")
    return True

# ============================================================================
# Main
# ============================================================================

def main():
    # Config
    pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand/train.pkl'
    pov_root = '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego'
    third_root = '/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd'
    output_dir = 'vis_hand_pipeline'
    num_samples = 20
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading PKL: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    data_list = data['data_list']
    total = len(data_list)
    print(f"Total samples: {total}")
    
    # Initialize Pipeline Simulators
    cropper = CropHandImages(hand_img_size=128)
    resizer = ResizeImageDualWithHand(hand_img_size=128)
    
    # Randomly select samples
    indices = random.sample(range(total), num_samples)
    
    for i, idx in enumerate(indices):
        sample = data_list[idx]
        output_filename = f"sample_{idx}_{i}.jpg"
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"Processing sample {idx} ({i+1}/{num_samples})...")
        visualize_sample(sample, pov_root, third_root, output_path, cropper, resizer)
        
    print(f"\nDone! Check {output_dir} for results.")

if __name__ == '__main__':
    main()
