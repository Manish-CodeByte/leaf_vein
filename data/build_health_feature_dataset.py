import os
import sys
import glob
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from Identification.Features.health_feature_extractor import extract_all_health_features

def build_split_csv(split_name, classes, out_csv_path):
    print(f"\n--- Extracting 47-Dimensional Features for Split: {split_name.upper()} ---")
    rows = []
    
    for cls in classes:
        cls_dir = os.path.join(BASE_DIR, "dataset", split_name, cls)
        if not os.path.exists(cls_dir):
            print(f"[!] Warning: Directory missing {cls_dir}")
            continue
            
        img_paths = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")) + 
                           glob.glob(os.path.join(cls_dir, "*.jpeg")) + 
                           glob.glob(os.path.join(cls_dir, "*.png")))
        
        print(f"Processing class '{cls}': {len(img_paths)} images")
        
        for img_path in img_paths:
            rel_path = os.path.relpath(img_path, BASE_DIR)
            grouped_dict, vector, feat_names = extract_all_health_features(img_path)
            
            if vector is None or grouped_dict is None:
                print(f"[!] ERROR: Feature extraction failed for {rel_path}")
                continue
                
            nan_cnt = np.sum(np.isnan(vector))
            inf_cnt = np.sum(np.isinf(vector))
            
            if nan_cnt > 0 or inf_cnt > 0:
                print(f"[!] ERROR: NaN/Inf detected in {rel_path}!")
                continue
                
            row_dict = {
                "image_path": rel_path,
                "label": cls
            }
            for name, val in zip(feat_names, vector):
                row_dict[name] = float(val)
                
            rows.append(row_dict)
            
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df.to_csv(out_csv_path, index=False)
    print(f"[OK] Saved {len(df)} rows to {os.path.relpath(out_csv_path, BASE_DIR)}")
    return df

def main():
    print("==================================================")
    print("BUILDING STAGE 2 HEALTH FEATURE CSV DATASETS")
    print("==================================================")
    
    classes = ["healthy", "pale", "dried"]
    
    train_csv = os.path.join(BASE_DIR, "outputs", "health_features_train.csv")
    val_csv   = os.path.join(BASE_DIR, "outputs", "health_features_val.csv")
    test_csv  = os.path.join(BASE_DIR, "outputs", "health_features_test.csv")
    
    df_train = build_split_csv("train", classes, train_csv)
    df_val   = build_split_csv("val", classes, val_csv)
    df_test  = build_split_csv("test", classes, test_csv)
    
    # Validation checks
    print("\n==================================================")
    print("DATASET INTEGRITY & VALIDATION SUMMARY")
    print("==================================================")
    print(f"Train samples count : {len(df_train)} (Target: 54)")
    print(f"Val samples count   : {len(df_val)} (Target: 12)")
    print(f"Test samples count  : {len(df_test)} (Target: 15)")
    
    train_counts = df_train['label'].value_counts().to_dict()
    val_counts   = df_val['label'].value_counts().to_dict()
    test_counts  = df_test['label'].value_counts().to_dict()
    
    print(f"Train class breakdown : {train_counts}")
    print(f"Val class breakdown   : {val_counts}")
    print(f"Test class breakdown  : {test_counts}")
    
    feat_cols_train = [c for c in df_train.columns if c not in ['image_path', 'label']]
    feat_cols_val   = [c for c in df_val.columns if c not in ['image_path', 'label']]
    feat_cols_test  = [c for c in df_test.columns if c not in ['image_path', 'label']]
    
    print(f"\nFeature count check:")
    print(f"  Train feature columns : {len(feat_cols_train)}")
    print(f"  Val feature columns   : {len(feat_cols_val)}")
    print(f"  Test feature columns  : {len(feat_cols_test)}")
    
    # Check NaNs and Infs across entire dataframes
    train_nans = df_train[feat_cols_train].isna().sum().sum()
    val_nans   = df_val[feat_cols_val].isna().sum().sum()
    test_nans  = df_test[feat_cols_test].isna().sum().sum()
    
    print(f"\nTotal NaN / Inf check:")
    print(f"  Train NaNs: {train_nans} | Val NaNs: {val_nans} | Test NaNs: {test_nans}")
    
    # Check for potential image path overlaps
    train_imgs = set(df_train['image_path'])
    val_imgs   = set(df_val['image_path'])
    test_imgs  = set(df_test['image_path'])
    
    overlap_tv = train_imgs.intersection(val_imgs)
    overlap_tt = train_imgs.intersection(test_imgs)
    overlap_vt = val_imgs.intersection(test_imgs)
    
    print(f"\nCross-split leakage check:")
    print(f"  Train <-> Val overlap : {len(overlap_tv)}")
    print(f"  Train <-> Test overlap: {len(overlap_tt)}")
    print(f"  Val   <-> Test overlap: {len(overlap_vt)}")
    
    if len(df_train) == 54 and len(df_val) == 12 and len(df_test) == 15 and len(feat_cols_train) == 47:
        print("\n[OK] FEATURE DATASET EXTRACTION COMPLETED SUCCESSFULLY & VALIDATED!")
    else:
        print("\n[!] WARNING: Dataset counts or dimensions differ from expected target!")

if __name__ == "__main__":
    main()
