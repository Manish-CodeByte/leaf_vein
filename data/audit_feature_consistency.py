import os
import sys
import glob
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from Identification.Features.health_feature_extractor import extract_all_health_features
from Identification.Features.nutrient_feature_extractor import extract_all_nutrient_features

def main():
    print("==================================================")
    print("PART H — FEATURE EXTRACTION AUDIT")
    print("==================================================")
    
    sample_imgs = [
        "dataset/test/healthy/healthy_test_01.jpg",
        "dataset/test/pale/pale_test_01.jpg",
        "dataset/test/dried/dried_test_01.jpg"
    ]
    
    feature_audit_rows = []
    
    for img_p in sample_imgs:
        abs_p = os.path.join(BASE_DIR, img_p)
        if not os.path.exists(abs_p):
            continue
            
        h_dict, h_vec, h_names = extract_all_health_features(abs_p)
        n_dict, n_vec, n_names = extract_all_nutrient_features(abs_p)
        
        # Audit Health Features
        feature_audit_rows.append({
            "image_path": img_p,
            "extractor": "health_feature_extractor.py",
            "feature_dim": len(h_vec) if h_vec is not None else 0,
            "has_nan": bool(np.isnan(h_vec).any()) if h_vec is not None else True,
            "has_inf": bool(np.isinf(h_vec).any()) if h_vec is not None else True,
            "vein_density": h_dict.get("vein", {}).get("vein_density", 0.0),
            "vein_thickness_mean": h_dict.get("_internal_vein_arch", {}).get("vein_thickness_mean", 0.0),
            "green_ratio": h_dict.get("discoloration", {}).get("green_area_ratio", 0.0),
            "yellow_ratio": h_dict.get("discoloration", {}).get("yellow_area_ratio", 0.0),
            "brown_ratio": h_dict.get("discoloration", {}).get("brown_area_ratio", 0.0),
            "status": "PASS" if h_vec is not None and len(h_vec) == 47 and not np.isnan(h_vec).any() else "FAIL"
        })
        
        # Audit Nutrient Features
        feature_audit_rows.append({
            "image_path": img_p,
            "extractor": "nutrient_feature_extractor.py",
            "feature_dim": len(n_vec) if n_vec is not None else 0,
            "has_nan": bool(np.isnan(n_vec).any()) if n_vec is not None else True,
            "has_inf": bool(np.isinf(n_vec).any()) if n_vec is not None else True,
            "vein_density": n_dict.get("vein_density", 0.0),
            "vein_thickness_mean": n_dict.get("vein_thickness_mean", 0.0),
            "green_ratio": n_dict.get("green_area_ratio", 0.0),
            "yellow_ratio": n_dict.get("yellow_area_ratio", 0.0),
            "brown_ratio": n_dict.get("brown_area_ratio", 0.0),
            "status": "PASS" if n_vec is not None and len(n_vec) == 47 and not np.isnan(n_vec).any() else "FAIL"
        })
        
    df_feat = pd.DataFrame(feature_audit_rows)
    out_csv = os.path.join(BASE_DIR, "outputs", "feature_consistency_report.csv")
    df_feat.to_csv(out_csv, index=False)
    
    print(df_feat.to_string(index=False))
    print(f"\n[OK] Saved feature consistency report CSV to: {os.path.relpath(out_csv, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    main()
