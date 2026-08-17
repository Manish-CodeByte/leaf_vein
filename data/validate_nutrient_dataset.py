import os
import sys
import glob
import hashlib
import cv2
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

VALID_CLASSES = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]

def main():
    print("==================================================")
    print("NUTRIENT DATASET QUALITY & INTEGRITY VALIDATION")
    print("==================================================")
    
    nut_dir = os.path.join(BASE_DIR, "dataset", "nutrient_development")
    meta_csv = os.path.join(nut_dir, "metadata.csv")
    
    if not os.path.exists(nut_dir):
        print(f"[!] ERROR: Nutrient directory missing at {nut_dir}")
        sys.exit(1)
        
    print(f"Inspecting directory: {os.path.relpath(nut_dir, BASE_DIR)}")
    
    # 1. Scan image files
    all_image_paths = []
    for root, dirs, files in os.walk(nut_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                all_image_paths.append(os.path.join(root, f))
                
    print(f"Total image files found: {len(all_image_paths)}")
    
    if len(all_image_paths) == 0:
        print("\n[!] DATASET STATUS: No nutrient-labelled images are currently available.")
        print("    Directories and metadata structures are initialized and ready for future dataset collection.")
        print("==================================================")
        return
        
    # Read metadata
    has_meta = os.path.exists(meta_csv)
    if has_meta:
        df_meta = pd.read_csv(meta_csv)
        print(f"Metadata rows found: {len(df_meta)}")
    else:
        print("[!] WARNING: metadata.csv is missing!")
        df_meta = pd.DataFrame()
        
    corrupted_count = 0
    blank_count = 0
    small_count = 0
    file_hashes = {}
    exact_duplicates = 0
    missing_plant_id = 0
    invalid_labels = 0
    
    for p in all_image_paths:
        rel_p = os.path.relpath(p, BASE_DIR)
        
        # Read check
        img = cv2.imread(p)
        if img is None:
            print(f"  [CORRUPTED] {rel_p}")
            corrupted_count += 1
            continue
            
        h, w, c = img.shape
        if h < 50 or w < 50:
            print(f"  [SMALL IMAGE <50px] {rel_p} ({w}x{h})")
            small_count += 1
            
        if np.std(img) < 2.0:
            print(f"  [BLANK / CONSTANT] {rel_p}")
            blank_count += 1
            
        # Hash check for exact byte duplicates
        hsh = hashlib.md5(img.tobytes()).hexdigest()
        if hsh in file_hashes:
            print(f"  [EXACT DUPLICATE] {rel_p} is identical to {file_hashes[hsh]}")
            exact_duplicates += 1
        else:
            file_hashes[hsh] = rel_p
            
        # Check class label directory
        cls = os.path.basename(os.path.dirname(p))
        if cls not in VALID_CLASSES:
            print(f"  [INVALID CLASS DIR] {rel_p} in directory '{cls}'")
            invalid_labels += 1
            
    print("\n--------------------------------------------------")
    print("VALIDATION SUMMARY")
    print("--------------------------------------------------")
    print(f"Total Images Scanned      : {len(all_image_paths)}")
    print(f"Corrupted / Unreadable    : {corrupted_count}")
    print(f"Blank / Flat Images       : {blank_count}")
    print(f"Extremely Small (<50px)   : {small_count}")
    print(f"Exact Duplicate Images    : {exact_duplicates}")
    print(f"Invalid Class Directory   : {invalid_labels}")
    print("==================================================")

if __name__ == "__main__":
    main()
