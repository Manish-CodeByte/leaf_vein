import os
import sys
import numpy as np
import cv2

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

from Identification.Features.health_feature_extractor import extract_all_health_features

def run_health_feature_tests():
    print("==================================================")
    print("TESTING STAGE 2 VEIN ARCHITECTURE & HEALTH FEATURES")
    print("==================================================")

    test_samples = [
        ("Healthy Leaf Sample", "dataset/train/healthy/healthy_train_01.jpg", "healthy"),
        ("Pale Leaf Sample", "dataset/train/pale/pale_train_01.jpg", "pale"),
        ("Dried Leaf Sample", "dataset/train/dried/dried_train_01.jpg", "dried"),
    ]

    out_dir = os.path.join(BASE_DIR, "outputs", "health_features")
    os.makedirs(out_dir, exist_ok=True)

    vector_lengths = []
    has_errors = False

    for label_name, img_rel_path, target_class in test_samples:
        img_path = os.path.join(BASE_DIR, img_rel_path)
        print(f"\n--------------------------------------------------")
        print(f"Testing: {label_name} ({img_rel_path})")
        print(f"Class: {target_class.upper()}")
        print("--------------------------------------------------")

        if not os.path.exists(img_path):
            print(f"[!] ERROR: Test image missing at {img_path}")
            has_errors = True
            continue

        grouped_dict, vector, feat_names = extract_all_health_features(img_path)

        if vector is None or grouped_dict is None:
            print(f"[!] ERROR: Feature extraction returned None for {img_rel_path}")
            has_errors = True
            continue

        nan_count = int(np.sum(np.isnan(vector)))
        inf_count = int(np.sum(np.isinf(vector)))
        vec_len = len(vector)
        vector_lengths.append(vec_len)

        vein = grouped_dict["vein"]
        discolor = grouped_dict["discoloration"]
        res = grouped_dict["_internal_res"]
        leaf_mask = res["binary_mask"]
        total_leaf_pixels = int(np.sum(leaf_mask > 0))

        green_px = int(round(discolor["green_area_ratio"] * total_leaf_pixels))
        yellow_px = int(round(discolor["yellow_area_ratio"] * total_leaf_pixels))
        brown_px = int(round(discolor["brown_area_ratio"] * total_leaf_pixels))
        sum_exclusive_ratios = discolor["green_area_ratio"] + discolor["yellow_area_ratio"] + discolor["brown_area_ratio"]

        print(f"Feature vector length: {vec_len}")
        print(f"NaN count            : {nan_count}")
        print(f"Inf count            : {inf_count}")
        print("\nVEIN ARCHITECTURE FEATURES:")
        print(f"  Vein density                    : {vein['vein_density']:.6f}")
        print(f"  Mean vein thickness             : {vein['vein_thickness_mean']:.4f} px")
        print(f"  Median vein thickness           : {vein['vein_thickness_median']:.4f} px")
        print(f"  Vein thickness std              : {vein['vein_thickness_std']:.4f} px")
        print(f"  Central vein density            : {vein['central_vein_density']:.6f}")
        print(f"  Peripheral vein density         : {vein['peripheral_vein_density']:.6f}")
        print(f"  Central/peripheral ratio        : {vein['central_peripheral_density_ratio']:.4f}")

        print("\nPIXEL COUNTS & COLOUR DISCOLORATION RATIOS:")
        print(f"  leaf_area_pixels                : {total_leaf_pixels}")
        print(f"  green_pixels                    : {green_px}")
        print(f"  yellow_pixels                   : {yellow_px}")
        print(f"  brown_pixels                    : {brown_px}")
        print(f"  green_area_ratio                : {discolor['green_area_ratio']:.4f} ({discolor['green_area_ratio']*100:.1f}%)")
        print(f"  yellow_area_ratio               : {discolor['yellow_area_ratio']:.4f} ({discolor['yellow_area_ratio']*100:.1f}%)")
        print(f"  brown_area_ratio                : {discolor['brown_area_ratio']:.4f} ({discolor['brown_area_ratio']*100:.1f}%)")
        print(f"  discoloration_ratio             : {discolor['discoloration_ratio']:.4f} ({discolor['discoloration_ratio']*100:.1f}%)")
        print(f"  Sum of exclusive colour ratios  : {sum_exclusive_ratios:.4f}")

        # Strict ratio validation bounds check
        ratios_valid = (
            0.0 <= discolor["green_area_ratio"] <= 1.0 and
            0.0 <= discolor["yellow_area_ratio"] <= 1.0 and
            0.0 <= discolor["brown_area_ratio"] <= 1.0 and
            0.0 <= discolor["discoloration_ratio"] <= 1.0 and
            sum_exclusive_ratios <= 1.0001
        )

        if not ratios_valid:
            print(f"[!] ERROR: Discoloration ratios out of physically valid bounds [0.0, 1.0]!")
            has_errors = True
        else:
            print(f"  [OK] Discoloration ratios are mathematically valid (0.0 <= ratio <= 1.0)")

        if nan_count > 0 or inf_count > 0:
            print(f"[!] ERROR: Invalid numeric values (NaN/Inf) detected in vector!")
            has_errors = True

        # Generate Diagnostic Visualizations
        vein_arch = grouped_dict["_internal_vein_arch"]

        orig_img = res["original"]
        preprocessed = res["preprocessed"]
        vein_mask = vein_arch["_vein_mask"]
        skeleton = vein_arch["_skeleton"]
        central_mask = vein_arch["_central_mask"]
        peripheral_mask = vein_arch["_peripheral_mask"]

        # Spatial region visualization (Central = Green, Peripheral = Blue)
        spatial_vis = preprocessed.copy()
        spatial_vis[central_mask > 0] = [0, 255, 0] # Green tint
        spatial_vis[peripheral_mask > 0] = [255, 0, 0] # Blue tint
        spatial_vis = cv2.addWeighted(preprocessed, 0.6, spatial_vis, 0.4, 0)

        # Vein overlay visualization
        overlay_vis = preprocessed.copy()
        overlay_vis[skeleton == 255] = [0, 0, 255] # Red skeleton lines

        cv2.imwrite(os.path.join(out_dir, f"{target_class}_1_original.jpg"), orig_img)
        cv2.imwrite(os.path.join(out_dir, f"{target_class}_2_segmented_leaf.jpg"), preprocessed)
        cv2.imwrite(os.path.join(out_dir, f"{target_class}_3_leaf_mask.jpg"), leaf_mask)
        cv2.imwrite(os.path.join(out_dir, f"{target_class}_4_vein_mask.jpg"), vein_mask)
        cv2.imwrite(os.path.join(out_dir, f"{target_class}_5_vein_skeleton.jpg"), skeleton)
        cv2.imwrite(os.path.join(out_dir, f"{target_class}_6_spatial_regions.jpg"), spatial_vis)
        cv2.imwrite(os.path.join(out_dir, f"{target_class}_7_vein_overlay.jpg"), overlay_vis)
        print(f"Saved diagnostic visualizations to: {out_dir}/ ({target_class}_*.jpg)")

    # Consistency Check
    all_lengths_identical = len(set(vector_lengths)) == 1 if len(vector_lengths) > 0 else False

    print("\n==================================================")
    print("NUMERICAL VALIDATION SUMMARY")
    print("==================================================")
    print(f"All Feature Vector Lengths Identical : {all_lengths_identical} (Length = {vector_lengths[0] if vector_lengths else 0})")
    print(f"Any NaN / Inf / Bound Errors        : {has_errors}")
    
    if not has_errors and all_lengths_identical:
        print("[OK] STAGE 2 FEATURE EXTRACTION PIPELINE PASSED ALL NUMERICAL & PHYSICAL VALIDATION CHECKS")
        print("==================================================")
        return True
    else:
        print("[!] FAILED NUMERICAL VALIDATION CHECKS")
        print("==================================================")
        return False

if __name__ == "__main__":
    success = run_health_feature_tests()
    sys.exit(0 if success else 1)
