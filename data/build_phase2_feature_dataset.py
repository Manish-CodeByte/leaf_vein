import os
import sys
import glob
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from Identification.Features.health_feature_extractor import extract_all_health_features

def extract_features_for_split(split_name):
    split_dir = os.path.join(BASE_DIR, "dataset", "health_binary", split_name)
    classes = ["healthy", "unhealthy"]
    
    rows = []
    failed_images = []
    
    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.exists(cls_dir):
            continue
            
        img_paths = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")) + 
                           glob.glob(os.path.join(cls_dir, "*.jpeg")) + 
                           glob.glob(os.path.join(cls_dir, "*.png")))
                           
        for img_p in img_paths:
            rel_p = os.path.relpath(img_p, BASE_DIR)
            grouped_dict, vector, feature_names = extract_all_health_features(img_p)
            
            if vector is None or grouped_dict is None:
                print(f"  [!] ERROR: Feature extraction failed for {rel_p}")
                failed_images.append(rel_p)
                continue
                
            row = {
                "image_path": rel_p,
                "binary_label": cls
            }
            
            for fname, val in zip(feature_names, vector):
                row[fname] = float(val)
                
            rows.append(row)
            
    df = pd.DataFrame(rows)
    return df, failed_images

def main():
    print("==================================================")
    print("PHASE 2 — HEALTH FEATURE EXTRACTION (HEALTHY VS UNHEALTHY)")
    print("==================================================")
    
    splits = ["train", "val", "test"]
    dfs = {}
    
    for split in splits:
        print(f"\nProcessing split '{split.upper()}'...")
        df_split, failed = extract_features_for_split(split)
        
        if len(failed) > 0:
            print(f"[!] CRITICAL ERROR: {len(failed)} images failed feature extraction in split '{split}'!")
            sys.exit(1)
            
        dfs[split] = df_split
        out_csv = os.path.join(BASE_DIR, "outputs", f"phase2_health_features_{split}.csv")
        df_split.to_csv(out_csv, index=False)
        print(f"[OK] Saved {len(df_split)} feature rows to: {os.path.relpath(out_csv, BASE_DIR)}")
        
    print("\n--------------------------------------------------")
    print("FEATURE EXTRACTION VALIDATION CHECKS")
    print("--------------------------------------------------")
    
    # 1. Feature Dimension Check
    feat_cols_train = [c for c in dfs["train"].columns if c not in ["image_path", "binary_label"]]
    feat_cols_val   = [c for c in dfs["val"].columns if c not in ["image_path", "binary_label"]]
    feat_cols_test  = [c for c in dfs["test"].columns if c not in ["image_path", "binary_label"]]
    
    dim_train = len(feat_cols_train)
    dim_val   = len(feat_cols_val)
    dim_test  = len(feat_cols_test)
    
    print(f"  Feature Dimensions Check:")
    print(f"    Train Feature Count : {dim_train} (Expected: 47)")
    print(f"    Val Feature Count   : {dim_val} (Expected: 47)")
    print(f"    Test Feature Count  : {dim_test} (Expected: 47)")
    
    if not (dim_train == dim_val == dim_test == 47):
        print("[!] ERROR: Feature dimension mismatch across splits!")
        sys.exit(1)
        
    print("  [OK] Feature dimensions are identical (47 features across all splits).")
    
    # 2. NaN & Inf Checks
    total_nan = 0
    total_inf = 0
    
    for split in splits:
        df = dfs[split]
        num_vals = df[feat_cols_train].values
        nan_count = np.isnan(num_vals).sum()
        inf_count = np.isinf(num_vals).sum()
        total_nan += nan_count
        total_inf += inf_count
        
    print(f"\n  NaN & Inf Check:")
    print(f"    Total NaN Count : {total_nan}")
    print(f"    Total Inf Count : {total_inf}")
    
    if total_nan > 0 or total_inf > 0:
        print("[!] ERROR: Feature matrix contains NaN or Inf values!")
        sys.exit(1)
        
    print("  [OK] Zero NaN and zero Inf values found across all feature matrices.")
    
    # 3. Area Ratios Bounds Check [0.0, 1.0]
    ratio_cols = [c for c in feat_cols_train if "ratio" in c or "discoloration" in c or "chlorosis" in c]
    invalid_ratios = 0
    
    for split in splits:
        df = dfs[split]
        for rc in ratio_cols:
            if rc in df.columns:
                vals = df[rc].values
                if (vals < 0.0).any() or (vals > 1.0).any():
                    print(f"    [!] Invalid ratio range in {split} column '{rc}': min={vals.min()}, max={vals.max()}")
                    invalid_ratios += 1
                    
    if invalid_ratios > 0:
        print("[!] ERROR: Ratio features out of bounds [0.0, 1.0]!")
        sys.exit(1)
        
    print(f"  [OK] All discoloration & area ratios strictly within physical bounds [0.0, 1.0].")
    
    # 4. Duplicate Image Paths & Leakage Check
    paths_train = set(dfs["train"]["image_path"])
    paths_val   = set(dfs["val"]["image_path"])
    paths_test  = set(dfs["test"]["image_path"])
    
    dup_train = len(dfs["train"]) - len(paths_train)
    dup_val   = len(dfs["val"]) - len(paths_val)
    dup_test  = len(dfs["test"]) - len(paths_test)
    
    leak_tv = paths_train.intersection(paths_val)
    leak_tt = paths_train.intersection(paths_test)
    leak_vt = paths_val.intersection(paths_test)
    
    print(f"\n  Path Duplicates & Leakage Check:")
    print(f"    Train Path Duplicates : {dup_train}")
    print(f"    Val Path Duplicates   : {dup_val}")
    print(f"    Test Path Duplicates  : {dup_test}")
    print(f"    Train <-> Val Overlap : {len(leak_tv)}")
    print(f"    Train <-> Test Overlap: {len(leak_tt)}")
    print(f"    Val <-> Test Overlap  : {len(leak_vt)}")
    
    if dup_train > 0 or dup_val > 0 or dup_test > 0 or len(leak_tv) > 0 or len(leak_tt) > 0 or len(leak_vt) > 0:
        print("[!] ERROR: Duplicate paths or cross-split leakage detected!")
        sys.exit(1)
        
    print("  [OK] Zero path duplicates and zero train/val/test data leakage.")
    
    print("\n==================================================")
    print("PHASE 2 HEALTH FEATURE EXTRACTION COMPLETE & VALIDATED")
    print("==================================================")

if __name__ == "__main__":
    main()
