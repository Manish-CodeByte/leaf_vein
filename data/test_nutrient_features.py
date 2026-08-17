import os
import sys
import glob
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from Identification.Features.nutrient_feature_extractor import extract_all_nutrient_features

def main():
    print("==================================================")
    print("NUTRIENT FEATURE EXTRACTOR VALIDATION TEST")
    print("==================================================")
    
    # Test on existing representative leaf images from dataset/test/
    test_imgs = [
        os.path.join(BASE_DIR, "dataset", "test", "healthy", "healthy_test_01.jpg"),
        os.path.join(BASE_DIR, "dataset", "test", "pale", "pale_test_01.jpg"),
        os.path.join(BASE_DIR, "dataset", "test", "dried", "dried_test_01.jpg")
    ]
    
    passed_all = True
    
    for p in test_imgs:
        if not os.path.exists(p):
            print(f"[!] WARNING: Test image not found at {p}")
            continue
            
        rel_p = os.path.relpath(p, BASE_DIR)
        print(f"\nTesting: {rel_p}")
        
        grouped_dict, vector, feature_names = extract_all_nutrient_features(p)
        
        if vector is None:
            print(f"  [!] FAILED: Feature extraction returned None for {rel_p}")
            passed_all = False
            continue
            
        dim = len(vector)
        has_nan = np.isnan(vector).any()
        has_inf = np.isinf(vector).any()
        
        # Check area ratio bounds [0, 1]
        disc = grouped_dict["discoloration"]
        r_disc = disc.get("discoloration_ratio", disc.get("chlorosis_ratio", 0.0))
        ratios = [disc["green_area_ratio"], disc["yellow_area_ratio"], disc["brown_area_ratio"], r_disc]
        ratios_valid = all(0.0 <= r <= 1.0 for r in ratios)
        
        # Check vein thickness EDT > 0
        vein_thick = grouped_dict["vein"]["vein_thickness_mean"]
        thick_valid = vein_thick >= 0.0
        
        print(f"  Feature Vector Dimension : {dim} (Expected: 47)")
        print(f"  Contains NaN             : {has_nan}")
        print(f"  Contains Inf             : {has_inf}")
        print(f"  Area Ratios Valid [0, 1]: {ratios_valid} (Green: {disc['green_area_ratio']}, Yellow: {disc['yellow_area_ratio']}, Brown: {disc['brown_area_ratio']}, Discoloration: {r_disc})")
        print(f"  Vein Thickness Mean (px) : {vein_thick:.4f} (Valid >= 0: {thick_valid})")
        
        if dim != 47 or has_nan or has_inf or not ratios_valid or not thick_valid:
            print(f"  [!] FAILED validation checks for {rel_p}")
            passed_all = False
        else:
            print(f"  [OK] PASSED all validation checks for {rel_p}")
            
    print("\n==================================================")
    if passed_all:
        print("[OK] NUTRIENT FEATURE EXTRACTION VALIDATED SUCCESSFULLY!")
    else:
        print("[!] NUTRIENT FEATURE EXTRACTION HAD ERRORS!")
    print("==================================================")

if __name__ == "__main__":
    main()
