import os
import sys
import glob
import hashlib
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def get_file_md5(filepath):
    try:
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return None

def main():
    print("==================================================")
    print("PART G — PHASE 2 DATA LEAKAGE AUDIT")
    print("==================================================")
    
    splits = ["dataset/train", "dataset/val", "dataset/test", "dataset/real_world_test", "dataset/augmented_train"]
    file_records = []
    hash_map = {}
    
    for split_dir in splits:
        abs_split = os.path.join(BASE_DIR, split_dir)
        if not os.path.exists(abs_split):
            continue
            
        for root, dirs, files in os.walk(abs_split):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    fp = os.path.join(root, f)
                    rel_p = os.path.relpath(fp, BASE_DIR).replace('\\\\', '/')
                    hsh = get_file_md5(fp)
                    
                    file_records.append({
                        "path": rel_p,
                        "split": split_dir,
                        "md5_hash": hsh,
                        "file_size": os.path.getsize(fp)
                    })
                    
                    if hsh not in hash_map:
                        hash_map[hsh] = []
                    hash_map[hsh].append(rel_p)
                    
    df_files = pd.DataFrame(file_records)
    
    leakage_rows = []
    for hsh, paths in hash_map.items():
        if len(paths) > 1:
            split_set = set(p.split('/')[1] for p in paths)
            is_cross_split = len(split_set) > 1
            leakage_rows.append({
                "md5_hash": hsh,
                "count": len(paths),
                "is_cross_split_leakage": is_cross_split,
                "splits_involved": "; ".join(sorted(split_set)),
                "file_paths": " | ".join(paths)
            })
            
    df_leakage = pd.DataFrame(leakage_rows if leakage_rows else [{
        "md5_hash": "N/A", "count": 0, "is_cross_split_leakage": False,
        "splits_involved": "NONE", "file_paths": "NONE"
    }])
    
    out_csv = os.path.join(BASE_DIR, "outputs", "phase2_leakage_report.csv")
    df_leakage.to_csv(out_csv, index=False)
    
    print(f"Total Images Hashed: {len(df_files)}")
    print(f"Unique Hashes       : {len(hash_map)}")
    print(f"Duplicate Groups    : {len(leakage_rows)}")
    
    cross_leaks = [r for r in leakage_rows if r["is_cross_split_leakage"]]
    print(f"Cross-Split Leakage Groups: {len(cross_leaks)}")
    if len(cross_leaks) == 0:
        print("[OK] VERIFIED 100% CLEAN: Zero cross-split data leakage detected!")
    else:
        print(f"[!] WARNING: {len(cross_leaks)} cross-split leakage groups detected!")
        
    print(f"[OK] Saved leakage report CSV to: {os.path.relpath(out_csv, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    main()
