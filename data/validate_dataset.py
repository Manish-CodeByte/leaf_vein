import os
import sys
import hashlib
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

SPLITS = ["train", "val", "test"]
CLASSES = ["healthy", "pale", "dried"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def compute_file_hash(filepath):
    """Computes MD5 hash of a file for exact duplicate and cross-split leakage detection."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def validate_dataset():
    print("==================================================")
    print("DATASET VALIDATION & INTEGRITY CHECK")
    print("==================================================")
    
    if not os.path.exists(DATASET_DIR):
        print(f"[!] ERROR: Dataset directory not found at: {DATASET_DIR}")
        return False
        
    counts = {split: {cls: 0 for cls in CLASSES} for split in SPLITS}
    invalid_files = []
    file_hashes = {} # hash -> (split, class, filename, filepath)
    cross_split_duplicates = []
    intra_split_duplicates = []
    
    total_images_scanned = 0
    
    for split in SPLITS:
        split_dir = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_dir):
            print(f"[!] WARNING: Split directory missing: {split_dir}")
            continue
            
        for cls in CLASSES:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir):
                print(f"[!] WARNING: Class directory missing: {cls_dir}")
                continue
                
            filenames = os.listdir(cls_dir)
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                filepath = os.path.join(cls_dir, fname)
                
                if ext not in VALID_EXTENSIONS:
                    invalid_files.append((filepath, f"Unsupported extension: {ext}"))
                    continue
                    
                # Try opening image to verify integrity
                try:
                    with Image.open(filepath) as img:
                        img.verify()
                except Exception as e:
                    invalid_files.append((filepath, f"Corrupt image file: {e}"))
                    continue
                    
                total_images_scanned += 1
                counts[split][cls] += 1
                
                # Hash check for duplicate / leakage detection
                file_hash = compute_file_hash(filepath)
                if file_hash in file_hashes:
                    prev_split, prev_cls, prev_fname, prev_path = file_hashes[file_hash]
                    if prev_split != split:
                        cross_split_duplicates.append((filepath, prev_path))
                    else:
                        intra_split_duplicates.append((filepath, prev_path))
                else:
                    file_hashes[file_hash] = (split, cls, fname, filepath)

    # Print Detailed Validation Report
    print("\nDataset validation")
    print("------------------")
    for split in SPLITS:
        print(f"{split.capitalize()}:")
        for cls in CLASSES:
            print(f"  {cls}: {counts[split][cls]}")
            
    print(f"\nTotal Images Scanned: {total_images_scanned}")
    print(f"Invalid / Corrupt Files: {len(invalid_files)}")
    print(f"Intra-split Duplicate Images: {len(intra_split_duplicates)}")
    print(f"Cross-split Duplicates (Data Leakage): {len(cross_split_duplicates)}")
    
    if len(invalid_files) > 0:
        print("\n[!] INVALID FILES ENCOUNTERED:")
        for path, reason in invalid_files:
            print(f"  - {path}: {reason}")
            
    if len(intra_split_duplicates) > 0:
        print("\n[!] INTRA-SPLIT DUPLICATES FOUND:")
        for path1, path2 in intra_split_duplicates:
            print(f"  - {path1} <==> {path2}")
            
    if len(cross_split_duplicates) > 0:
        print("\n[!] CRITICAL: DATA LEAKAGE DETECTED (Cross-split duplicates):")
        for path1, path2 in cross_split_duplicates:
            print(f"  - LEAK: {path1} <==> {path2}")
        print("Potential leakage: DETECTED - STOPPING PIPELINE!")
        return False
    else:
        print("\nPotential leakage: NONE")
        
    # Check for severe class imbalance
    for split in SPLITS:
        cls_counts = [counts[split][c] for c in CLASSES]
        if min(cls_counts) == 0:
            print(f"[!] ERROR: Split '{split}' has 0 images in one or more classes!")
            return False
            
    print("\n==================================================")
    print("[OK] DATASET PASSED ALL INTEGRITY & LEAKAGE CHECKS")
    print("==================================================")
    return True

if __name__ == "__main__":
    success = validate_dataset()
    sys.exit(0 if success else 1)
