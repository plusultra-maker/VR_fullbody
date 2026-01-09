
import os
import pickle
import cv2
import argparse
import multiprocessing
from tqdm import tqdm
import shutil

def check_image(args):
    """
    Checks if an image is corrupted.
    Returns None if good, (path, error_msg) if corrupted.
    """
    img_path = args
    if not os.path.exists(img_path):
        return (img_path, "File not found")
    
    try:
        # Try to read the image
        img = cv2.imread(img_path)
        if img is None:
            return (img_path, "cv2.imread returned None")
        # Optional: check dimensions?
        if img.shape[0] == 0 or img.shape[1] == 0:
             return (img_path, "Image has 0 dimension")
        
        return None  # Good image
    except Exception as e:
        return (img_path, str(e))

def process_pkl(pkl_path, pov_root, third_root, num_workers=32):
    print(f"\nProcessing {pkl_path}...")
    
    if not os.path.exists(pkl_path):
        print(f"File not found: {pkl_path}")
        return

    # Backup
    backup_path = pkl_path + '.bak'
    if not os.path.exists(backup_path):
        print(f"Creating backup: {backup_path}")
        shutil.copy2(pkl_path, backup_path)
    else:
        print(f"Backup already exists: {backup_path}")

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    original_len = len(data_list)
    print(f"Original samples: {original_len}")

    # Prepare list of images to check
    # We need to map images back to indices to remove them
    # But since we need to remove the whole item if ANY of its images is corrupt
    # we can check all images, gather set of corrupt paths, then filter.
    
    all_img_paths = set()
    for item in data_list:
        pov_path = os.path.join(pov_root, item['pov_img_path'])
        third_path = os.path.join(third_root, item['3rd_img_path'])
        all_img_paths.add(pov_path)
        all_img_paths.add(third_path)
    
    sorted_paths = sorted(list(all_img_paths))
    print(f"Checking {len(sorted_paths)} unique images...")

    pool = multiprocessing.Pool(processes=num_workers)
    results = list(tqdm(pool.imap(check_image, sorted_paths), total=len(sorted_paths)))
    pool.close()
    pool.join()

    # Collect corrupt images
    corrupt_images = set()
    for res in results:
        if res is not None:
            path, reason = res
            print(f"❌ Corrupt: {path} ({reason})")
            corrupt_images.add(path)
            
    print(f"Found {len(corrupt_images)} corrupt images.")

    if len(corrupt_images) == 0:
        print("No corrupt images found. PKL is clean.")
        return

    # Filter data_list
    clean_data_list = []
    removed_count = 0
    
    for item in data_list:
        pov_path = os.path.join(pov_root, item['pov_img_path'])
        third_path = os.path.join(third_root, item['3rd_img_path'])
        
        if pov_path in corrupt_images or third_path in corrupt_images:
            removed_count += 1
        else:
            clean_data_list.append(item)
            
    print(f"Removed {removed_count} samples involving corrupt images.")
    print(f"Remaining samples: {len(clean_data_list)}")
    
    data['data_list'] = clean_data_list
    
    print(f"Saving cleaned PKL to {pkl_path}...")
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)
    print("Done.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl_dir', type=str, required=True, help='Directory containing train.pkl and val.pkl')
    parser.add_argument('--pov_root', type=str, default='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego')
    parser.add_argument('--third_root', type=str, default='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd')
    parser.add_argument('--workers', type=int, default=32)
    
    args = parser.parse_args()
    
    pkl_files = ['train.pkl', 'val.pkl', 'train_debug.pkl']
    
    for pkl_file in pkl_files:
        full_path = os.path.join(args.pkl_dir, pkl_file)
        if os.path.exists(full_path):
            process_pkl(full_path, args.pov_root, args.third_root, args.workers)

if __name__ == '__main__':
    main()
