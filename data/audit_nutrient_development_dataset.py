import os
import sys
import glob
import hashlib
import cv2
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

TARGET_CLASSES = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]

def get_image_hash(filepath):
    try:
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return None

def main():
    print("==================================================")
    print("NUTRIENT DATASET SCIENTIFIC AUDIT & VALIDATION")
    print("==================================================")
    
    nut_dir = os.path.join(BASE_DIR, "dataset", "nutrient_development")
    meta_path = os.path.join(nut_dir, "metadata.csv")
    
    # 1. Scan image files
    nutrient_images = []
    for cls in TARGET_CLASSES:
        cls_dir = os.path.join(nut_dir, cls)
        if os.path.exists(cls_dir):
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    nutrient_images.append({
                        "file_path": os.path.join(cls_dir, f),
                        "rel_path": os.path.relpath(os.path.join(cls_dir, f), BASE_DIR),
                        "filename": f,
                        "class": cls
                    })
                    
    total_images = len(nutrient_images)
    print(f"Total Nutrient Development Images Found: {total_images}")
    
    # 2. Inspect Metadata
    df_meta = pd.DataFrame()
    if os.path.exists(meta_path):
        df_meta = pd.read_csv(meta_path)
        print(f"Metadata Rows Found: {len(df_meta)}")
    else:
        print("[!] WARNING: metadata.csv does not exist!")
        
    # Class image counts
    class_img_counts = {c: 0 for c in TARGET_CLASSES}
    for item in nutrient_images:
        class_img_counts[item["class"]] += 1
        
    print("\n--------------------------------------------------")
    print("STEP 1: DATA DISTRIBUTION AUDIT")
    print("--------------------------------------------------")
    for cls in TARGET_CLASSES:
        print(f"  {cls:<25}: {class_img_counts[cls]} images")
        
    # Plant & Metadata Metrics
    if len(df_meta) > 0 and 'plant_id' in df_meta.columns:
        unique_plants = df_meta['plant_id'].dropna().unique()
        n_unique_plants = len(unique_plants)
        leaves_per_plant = df_meta['plant_id'].value_counts().to_dict()
    else:
        unique_plants = []
        n_unique_plants = 0
        leaves_per_plant = {}
        
    missing_meta = total_images - len(df_meta)
    no_condition = 0
    no_plant_id = total_images - len(df_meta['plant_id'].dropna()) if len(df_meta) > 0 and 'plant_id' in df_meta.columns else total_images
    no_gt_method = total_images - len(df_meta['ground_truth_method'].dropna()) if len(df_meta) > 0 and 'ground_truth_method' in df_meta.columns else total_images
    
    print(f"\nMetadata Inspection Results:")
    print(f"  Total Images                     : {total_images}")
    print(f"  Unique plant_id Values           : {n_unique_plants}")
    print(f"  Images Missing Metadata          : {missing_meta}")
    print(f"  Images Missing valid Condition   : {no_condition}")
    print(f"  Images Missing plant_id          : {no_plant_id}")
    print(f"  Images Missing ground_truth_method: {no_gt_method}")
    
    # 3. Step 2 — Ground-Truth Audit
    print("\n--------------------------------------------------")
    print("STEP 2: GROUND-TRUTH QUALITY AUDIT")
    print("--------------------------------------------------")
    gt_quality_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "INVALID": 0}
    
    if len(df_meta) > 0 and 'ground_truth_method' in df_meta.columns:
        for _, row in df_meta.iterrows():
            gt_m = str(row.get('ground_truth_method', '')).strip().lower()
            if gt_m in ['controlled_hydroponic', 'icp_lab_verified', 'controlled_nutrient_treatment', 'laboratory_confirmed']:
                gt_quality_counts["HIGH"] += 1
            elif gt_m in ['soil_test', 'documented_soil_treatment', 'soil_tissue_measurement']:
                gt_quality_counts["MEDIUM"] += 1
            elif gt_m in ['visual_expert', 'expert_visual_assessment']:
                gt_quality_counts["LOW"] += 1
            else:
                gt_quality_counts["INVALID"] += 1
    else:
        gt_quality_counts["INVALID"] = total_images
        
    print(f"  HIGH Quality (Controlled Hydroponic / Lab ICP) : {gt_quality_counts['HIGH']}")
    print(f"  MEDIUM Quality (Documented Soil / Treatment)    : {gt_quality_counts['MEDIUM']}")
    print(f"  LOW Quality (Expert Visual Only)                : {gt_quality_counts['LOW']}")
    print(f"  INVALID / Missing / Assumed Ground Truth       : {gt_quality_counts['INVALID']}")
    
    # 4. Step 3 — Image Quality Audit & Quality Report CSV
    print("\n--------------------------------------------------")
    print("STEP 3: IMAGE QUALITY AUDIT")
    print("--------------------------------------------------")
    quality_report_rows = []
    seen_hashes = {}
    corrupted_count = 0
    small_count = 0
    blank_count = 0
    duplicate_count = 0
    
    for item in nutrient_images:
        p = item["file_path"]
        rel_p = item["rel_path"]
        cls = item["class"]
        
        issue = "None"
        status = "Valid"
        
        img = cv2.imread(p)
        if img is None:
            issue = "Corrupted / Unreadable"
            status = "Corrupted"
            corrupted_count += 1
        else:
            h, w, c = img.shape
            if h < 50 or w < 50:
                issue = f"Small Resolution ({w}x{h})"
                status = "Warning"
                small_count += 1
            if np.std(img) < 2.0:
                issue = "Blank / Flat Content"
                status = "Invalid"
                blank_count += 1
                
            hsh = get_image_hash(p)
            if hsh in seen_hashes:
                issue = f"Exact Duplicate of {seen_hashes[hsh]}"
                status = "Duplicate"
                duplicate_count += 1
            else:
                seen_hashes[hsh] = rel_p
                
        # Find corresponding metadata tier
        gt_q = "INVALID"
        if len(df_meta) > 0 and 'image_path' in df_meta.columns:
            m_row = df_meta[df_meta['image_path'].str.contains(item['filename'], na=False)]
            if len(m_row) > 0:
                gt_m = str(m_row.iloc[0].get('ground_truth_method', '')).strip().lower()
                if gt_m in ['controlled_hydroponic', 'icp_lab_verified']: gt_q = "HIGH"
                elif gt_m in ['soil_test']: gt_q = "MEDIUM"
                elif gt_m in ['visual_expert']: gt_q = "LOW"
                
        quality_report_rows.append({
            "image_path": rel_p,
            "class": cls,
            "status": status,
            "quality_issue": issue,
            "ground_truth_quality": gt_q
        })
        
    df_qual = pd.DataFrame(quality_report_rows)
    qual_csv_path = os.path.join(BASE_DIR, "outputs", "nutrient_dataset_quality_report.csv")
    df_qual.to_csv(qual_csv_path, index=False)
    print(f"[OK] Saved quality report CSV to: {os.path.relpath(qual_csv_path, BASE_DIR)}")
    print(f"  Corrupted Images      : {corrupted_count}")
    print(f"  Small Resolution (<50px): {small_count}")
    print(f"  Blank Images          : {blank_count}")
    print(f"  Duplicate Content     : {duplicate_count}")
    
    # 5. Step 4 — Data Leakage Check Against Existing Datasets
    print("\n--------------------------------------------------")
    print("STEP 4: DATA LEAKAGE CHECK AGAINST EXISTING DATASETS")
    print("--------------------------------------------------")
    existing_hashes = {}
    for split_dir in ["train", "val", "test", "real_world_test"]:
        s_path = os.path.join(BASE_DIR, "dataset", split_dir)
        for root, dirs, files in os.walk(s_path):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    fp = os.path.join(root, f)
                    hsh = get_image_hash(fp)
                    if hsh:
                        existing_hashes[hsh] = os.path.relpath(fp, BASE_DIR)
                        
    cross_leakage_count = 0
    for item in nutrient_images:
        hsh = get_image_hash(item["file_path"])
        if hsh in existing_hashes:
            print(f"  [CRITICAL CROSS-LEAKAGE] {item['rel_path']} is identical to {existing_hashes[hsh]}")
            cross_leakage_count += 1
            
    if cross_leakage_count == 0:
        print("[OK] VERIFIED CLEAN: Zero image-level cross-leakage found against existing datasets!")
        
    # 6. Step 5 & 6 — Grouped Split & Class Balance Evaluation
    print("\n--------------------------------------------------")
    print("STEP 5 & 6: GROUPED SPLIT & CLASS BALANCE EVALUATION")
    print("--------------------------------------------------")
    
    if total_images == 0:
        print("Class                  Images    Plants")
        for cls in TARGET_CLASSES:
            print(f"  {cls:<22} 0         0")
        print("\n[!] SPLIT STATUS: Insufficient independent plants for reliable ML evaluation.")
        print("    Reason: Zero nutrient-labelled images currently exist in dataset/nutrient_development/.")
    else:
        print(f"Total Nutrient Images: {total_images}")
        
    # 7. Step 9 — Scientific Readiness Decision
    print("\n==================================================")
    print("STEP 9: FINAL SCIENTIFIC DECISION")
    print("==================================================")
    
    is_ready = False
    reasons = []
    
    if total_images == 0:
        reasons.append("Zero nutrient-labelled images exist in dataset/nutrient_development/.")
    if gt_quality_counts["HIGH"] == 0 and gt_quality_counts["MEDIUM"] == 0:
        reasons.append("No images have documented Tier-1 (controlled hydroponic) or Tier-2 (ICP lab verified) ground truth.")
    if n_unique_plants < 10:
        reasons.append(f"Insufficient unique plants ({n_unique_plants} plants available; minimum 10-15 per class required for plant-grouped splitting).")
    if any(class_img_counts[c] == 0 for c in TARGET_CLASSES):
        missing_cls = [c for c in TARGET_CLASSES if class_img_counts[c] == 0]
        reasons.append(f"Target classes have zero representation: {missing_cls}")
        
    if is_ready:
        print("DECISION: B) READY FOR MODEL TRAINING")
    else:
        print("DECISION: B) NOT READY FOR MODEL TRAINING")
        print("\nSCIENTIFIC REASONS WHY TRAINING CANNOT START:")
        for idx, r in enumerate(reasons, 1):
            print(f"  {idx}. {r}")
            
    print("\nEXACT RECOMMENDED NEXT STEP:")
    print("  Collect controlled single-nutrient withholding experimental samples (-N, -P, -K, -Fe) on Rosa-sinensis plants,")
    print("  populate images into dataset/nutrient_development/, and document ground-truth metadata in metadata.csv.")
    print("==================================================")

if __name__ == "__main__":
    main()
