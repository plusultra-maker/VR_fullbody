import os

file_path = '/home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py'

with open(file_path, 'r') as f:
    lines = f.readlines()

print(f"Original line count: {len(lines)}")

# Find the start of project_fisheye_ego
start_idx = -1
for i, line in enumerate(lines):
    if "def project_fisheye_ego" in line:
        start_idx = i
        break

if start_idx == -1:
    print("project_fisheye_ego not found")
    exit(1)

print(f"First project_fisheye_ego found at line {start_idx}")

# The content we want to keep is roughly up to start_idx + length of function + length of project_pinhole_ego + rest of file (without duplicates)
# But since the file is corrupted with duplicates, we need to be careful.

# Let's look for the second occurrence of project_fisheye_ego
second_idx = -1
for i in range(start_idx + 1, len(lines)):
    if "def project_fisheye_ego" in line: # Wait, line variable is not updated in loop
        pass

for i in range(start_idx + 1, len(lines)):
    if "def project_fisheye_ego" in lines[i]:
        second_idx = i
        break

if second_idx != -1:
    print(f"Second project_fisheye_ego found at line {second_idx}")
    print(f"Truncating file at line {second_idx}")
    
    # We truncate at second_idx, but we also need to check if the content between start_idx and second_idx is correct.
    # The content between start_idx and second_idx contains:
    # 1. project_fisheye_ego
    # 2. project_pinhole_ego (broken version)
    # 3. compute_2d_joints_3rd_view
    # 4. ...
    
    # Wait, if the duplication period is 316 lines, then we are missing a lot of code if we just keep 316 lines?
    # No, the duplication seems to be appending the same block over and over.
    
    # Let's check what was supposed to be there.
    # In the original file, init_mmdet_detector was there.
    # If it's missing between start_idx and second_idx, then we lost it.
    
    # Let's search for init_mmdet_detector in the whole file.
    found_mmdet = False
    for line in lines:
        if "def init_mmdet_detector" in line:
            found_mmdet = True
            break
    
    if not found_mmdet:
        print("init_mmdet_detector NOT found in the file! It might have been overwritten.")
        # We need to restore it from another file or rewrite it.
        # Fortunately, I have the code for init_mmdet_detector from the read_file output earlier (lines 550-650 of original file).
        
    # So the plan is:
    # 1. Keep lines 0 to start_idx (exclusive).
    # 2. Append correct project_fisheye_ego.
    # 3. Append correct project_pinhole_ego.
    # 4. Append init_mmdet_detector (restored).
    # 5. Append the rest of the file... but where is the rest?
    
    # If the file was overwritten by duplicates, maybe the rest of the file is gone?
    # Let's hope the duplicates are appended to the END of the original file.
    # If so, the original file content should be intact up to the point where I inserted.
    
    # I inserted at line 604.
    # The original file had 2506 lines.
    # So lines 604 to 2506 should be there?
    # But I see duplicates starting at line 934.
    # 934 - 604 = 330 lines.
    
    # It seems I replaced a chunk of code with the duplicates?
    # Or maybe I inserted the duplicates?
    
    # Let's try to find where the "rest of the file" starts.
    # I'll look for "class BedlamDataset" or something similar which should be in the file.
    
    class_idx = -1
    for i, line in enumerate(lines):
        if "class BedlamDataset" in line:
            class_idx = i
            break
            
    print(f"class BedlamDataset found at line {class_idx}")
    
    if class_idx == -1:
        print("CRITICAL: BedlamDataset class not found. The file is severely damaged.")
    
else:
    print("Only one project_fisheye_ego found. Maybe the file is not duplicated?")

