import os
import cv2
import glob
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import argparse

def validate_image(img_path):
    try:
        # Read as bytes first to match mmcv behavior
        with open(img_path, 'rb') as f:
            content = f.read()
        
        if len(content) == 0:
            return img_path, "Empty file"
            
        # Try to decode
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return img_path, "Decode failed (None)"
            
        return None, None
    except Exception as e:
        return img_path, str(e)

import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Validate image dataset")
    parser.add_argument('--dirs', nargs='+', required=True, help="Directories to check")
    parser.add_argument('--workers', type=int, default=16, help="Number of threads")
    args = parser.parse_args()

    for d in args.dirs:
        print(f"Scanning directory: {d}")
        # Find all png/jpg files
        # Using glob recursively if needed, but here structure is flat
        files = glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg"))
        print(f"Found {len(files)} images.")
        
        corrupt_files = []
        
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(tqdm(executor.map(validate_image, files), total=len(files)))
            
        for path, error in results:
            if path:
                print(f"[CORRUPT] {path}: {error}")
                corrupt_files.append(path)
                
        print(f"Finished scanning {d}. Found {len(corrupt_files)} corrupt files.")
        if corrupt_files:
            with open("corrupt_images.txt", "a") as f:
                for path in corrupt_files:
                    f.write(f"{path}\n")

if __name__ == "__main__":
    main()
