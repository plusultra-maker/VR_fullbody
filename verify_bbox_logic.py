import numpy as np
import cv2
import os

def compute_bbox_old(wrist_2d, finger_joints_2d, expansion_ratio=1.25):
    valid_fingers = []
    for j in finger_joints_2d:
        valid_fingers.append(j)
    valid_fingers = np.array(valid_fingers)
    
    deltas = np.abs(valid_fingers - wrist_2d)
    max_delta_x = np.max(deltas[:, 0])
    max_delta_y = np.max(deltas[:, 1])
    L = max(max_delta_x, max_delta_y)
    L = max(L, 10.0)
    
    L_loose = L * expansion_ratio
    
    bbox = np.array([
        wrist_2d[0] - L_loose,
        wrist_2d[1] - L_loose,
        2 * L_loose,
        2 * L_loose
    ])
    return bbox

def compute_bbox_new(wrist_2d, finger_joints_2d, expansion_ratio=1.25):
    valid_points = [wrist_2d]
    for j in finger_joints_2d:
        valid_points.append(j)
    valid_points = np.array(valid_points)
    
    x_min = np.min(valid_points[:, 0])
    x_max = np.max(valid_points[:, 0])
    y_min = np.min(valid_points[:, 1])
    y_max = np.max(valid_points[:, 1])
    
    c_x = (x_min + x_max) / 2.0
    c_y = (y_min + y_max) / 2.0
    
    w = x_max - x_min
    h = y_max - y_min
    
    L = max(w, h)
    L = max(L, 20.0)
    
    L_loose = L * expansion_ratio
    
    bbox = np.array([
        c_x - L_loose / 2.0,
        c_y - L_loose / 2.0,
        L_loose,
        L_loose
    ])
    return bbox

def draw_bbox(img, bbox, color, label):
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
    cv2.putText(img, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

def main():
    # Create a dummy image
    img_size = 512
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    
    # Define dummy hand points (Wrist at center-ish, fingers spread out)
    wrist = np.array([256, 256])
    
    # Fingers: Thumb, Index, Middle, Ring, Pinky (random spread)
    # Let's say hand is pointing up-right
    fingers = np.array([
        [280, 240], # Thumb
        [290, 210], # Index
        [280, 200], # Middle
        [260, 205], # Ring
        [240, 220], # Pinky
        # Add some intermediate joints
        [270, 245], [280, 225],
        [260, 230]
    ])
    
    # Draw points
    cv2.circle(img, tuple(wrist), 5, (0, 255, 255), -1) # Yellow Wrist
    for f in fingers:
        cv2.circle(img, tuple(f), 3, (255, 255, 0), -1) # Cyan Fingers
        
    # Compute BBoxes
    bbox_old = compute_bbox_old(wrist, fingers)
    bbox_new = compute_bbox_new(wrist, fingers)
    
    # Draw BBoxes
    draw_bbox(img, bbox_old, (0, 0, 255), "Old (Wrist-Centered)") # Red
    draw_bbox(img, bbox_new, (0, 255, 0), "New (Tight Fit)")      # Green
    
    # Save
    cv2.imwrite("bbox_logic_comparison.jpg", img)
    print("Saved bbox_logic_comparison.jpg")

if __name__ == "__main__":
    main()
