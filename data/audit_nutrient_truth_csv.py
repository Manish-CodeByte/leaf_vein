import os
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def main():
    print("==================================================")
    print("PARTS K & L — NUTRIENT TRUTH AUDIT & GROUND TRUTH VALIDATION")
    print("==================================================")
    
    classes = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]
    audit_rows = []
    
    nut_dir = os.path.join(BASE_DIR, "dataset", "nutrient_development")
    meta_p  = os.path.join(nut_dir, "metadata.csv")
    
    df_meta = pd.DataFrame()
    if os.path.exists(meta_p):
        try:
            df_meta = pd.read_csv(meta_p)
        except Exception:
            pass
            
    for cls in classes:
        cls_dir = os.path.join(nut_dir, cls)
        img_count = 0
        if os.path.exists(cls_dir):
            img_count = len([f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            
        m_count = 0
        plants = 0
        high_gt = 0
        med_gt = 0
        low_gt = 0
        invalid_gt = 0
        
        if len(df_meta) > 0 and 'nutrient_condition' in df_meta.columns:
            sub = df_meta[df_meta['nutrient_condition'] == cls]
            m_count = len(sub)
            if 'plant_id' in sub.columns:
                plants = sub['plant_id'].nunique()
            if 'ground_truth_method' in sub.columns:
                gt_list = sub['ground_truth_method'].astype(str).str.lower().tolist()
                high_gt = sum(1 for g in gt_list if 'hydroponic' in g or 'icp' in g or 'lab' in g)
                med_gt  = sum(1 for g in gt_list if 'soil' in g or 'fertilizer' in g or 'treatment' in g)
                low_gt  = sum(1 for g in gt_list if 'visual' in g or 'expert' in g)
                invalid_gt = sum(1 for g in gt_list if 'simulated' in g or 'random' in g or 'assumed' in g or 'unknown' in g)
                
        audit_rows.append({
            "class_name": cls,
            "physical_image_count": img_count,
            "metadata_row_count": m_count,
            "unique_independent_plants": plants,
            "high_quality_ground_truth": high_gt,
            "medium_quality_ground_truth": med_gt,
            "low_quality_ground_truth": low_gt,
            "invalid_simulated_ground_truth": invalid_gt,
            "training_readiness_status": "INSUFFICIENT DATA" if img_count == 0 else ("VALID" if high_gt + med_gt > 0 else "INVALID GROUND TRUTH")
        })
        
    df_audit = pd.DataFrame(audit_rows)
    out_csv = os.path.join(BASE_DIR, "outputs", "nutrient_truth_audit.csv")
    df_audit.to_csv(out_csv, index=False)
    
    print(df_audit.to_string(index=False))
    print(f"\n[OK] Saved nutrient truth audit CSV to: {os.path.relpath(out_csv, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    main()
