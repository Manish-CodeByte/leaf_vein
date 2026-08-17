import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from ImagePreprocessing.preprocessing import preprocess_image
from Identification.Features.health_feature_extractor import extract_all_health_features

def main():
    print("==================================================")
    print("PHASE 2 EXTERNAL VALIDATION — INFERENCE ONLY")
    print("==================================================")
    
    # 1. Model & Artifact Paths Verification
    model_rel_path  = "model/best_phase2_health_model.pkl"
    scaler_rel_path = "model/phase2_health_scaler.pkl"
    names_rel_path  = "model/phase2_health_feature_names.json"
    
    model_abs_path  = os.path.join(BASE_DIR, model_rel_path)
    scaler_abs_path = os.path.join(BASE_DIR, scaler_rel_path)
    names_abs_path  = os.path.join(BASE_DIR, names_rel_path)
    
    print(f"[VERIFICATION] Loading Phase 2 Model from EXACT path: {model_abs_path}")
    print(f"[VERIFICATION] Loading Scaler from EXACT path    : {scaler_abs_path}")
    print(f"[VERIFICATION] Loading Feature Names from        : {names_abs_path}")
    
    if not os.path.exists(model_abs_path):
        raise FileNotFoundError(f"Model file missing: {model_abs_path}")
    if not os.path.exists(scaler_abs_path):
        raise FileNotFoundError(f"Scaler file missing: {scaler_abs_path}")
    if not os.path.exists(names_abs_path):
        raise FileNotFoundError(f"Feature names file missing: {names_abs_path}")
        
    model  = joblib.load(model_abs_path)
    scaler = joblib.load(scaler_abs_path)
    with open(names_abs_path, 'r', encoding='utf-8') as f:
        feature_names = json.load(f)
        
    print(f"[VERIFICATION] Model Class Type      : {type(model).__name__}")
    print(f"[VERIFICATION] Input Feature Count   : {len(feature_names)}")
    print(f"[VERIFICATION] Model Target Classes  : {list(model.classes_)}")
    print(f"[VERIFICATION] Decision Threshold    : 0.50 (Default probability cutoff)")
    print("--------------------------------------------------")
    
    # 2. Scan external validation dataset
    ext_dir = os.path.join(BASE_DIR, "dataset", "phase2_external_check")
    
    h_dir = os.path.join(ext_dir, "healthy")
    u_dir = os.path.join(ext_dir, "unhealthy")
    
    h_imgs = [os.path.join(h_dir, f) for f in os.listdir(h_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))] if os.path.exists(h_dir) else []
    u_imgs = [os.path.join(u_dir, f) for f in os.listdir(u_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))] if os.path.exists(u_dir) else []
    
    all_tasks = [(fp, "healthy") for fp in h_imgs] + [(fp, "unhealthy") for fp in u_imgs]
    
    print(f"Total External Validation Images Found: {len(all_tasks)}")
    print(f"  - Healthy Ground Truth   : {len(h_imgs)}")
    print(f"  - Unhealthy Ground Truth : {len(u_imgs)}")
    print("--------------------------------------------------")
    
    results = []
    
    for fp, ground_truth in all_tasks:
        filename = os.path.basename(fp)
        rel_p = os.path.relpath(fp, BASE_DIR).replace('\\\\', '/')
        
        # Exact same feature extraction pipeline
        fdict, fvector, fnames = extract_all_health_features(fp)
        if fvector is None:
            print(f"[!] Extraction failed for {filename}")
            continue
            
        flat_fdict = {fnm: float(v) for fnm, v in zip(fnames, fvector)}
        
        # Align 39 features in exact model order
        input_vec = [flat_fdict[fnm] for fnm in feature_names]
        
        # Transform using saved training scaler
        scaled_vec = scaler.transform([input_vec])
        
        # Predict class & probabilities
        pred_class = model.predict(scaled_vec)[0]
        probs = model.predict_proba(scaled_vec)[0]
        
        # Probabilities mapping
        classes_list = list(model.classes_)
        healthy_idx = classes_list.index("healthy")
        unhealthy_idx = classes_list.index("unhealthy")
        
        prob_healthy   = float(probs[healthy_idx])
        prob_unhealthy = float(probs[unhealthy_idx])
        confidence     = float(np.max(probs))
        
        is_correct = (pred_class == ground_truth)
        
        res_row = {
            "Filename": filename,
            "image_path": rel_p,
            "Ground Truth": ground_truth,
            "Predicted Class": pred_class,
            "Healthy Probability": round(prob_healthy, 4),
            "Unhealthy Probability": round(prob_unhealthy, 4),
            "Confidence": round(confidence, 4),
            "Result": "Correct" if is_correct else "Incorrect"
        }
        results.append(res_row)
        
        print(f"\nImage: {filename}")
        print(f"  Ground Truth          : {ground_truth.upper()}")
        print(f"  Predicted Class       : {pred_class.upper()}")
        print(f"  Healthy Probability   : {prob_healthy:.4f} ({prob_healthy*100:.2f}%)")
        print(f"  Unhealthy Probability : {prob_unhealthy:.4f} ({prob_unhealthy*100:.2f}%)")
        print(f"  Confidence            : {confidence:.4f} ({confidence*100:.2f}%)")
        print(f"  Status                : {'[CORRECT]' if is_correct else '[INCORRECT]'}")
        
    # Save CSV
    df_res = pd.DataFrame(results)
    out_csv_path = os.path.join(BASE_DIR, "outputs", "phase2_external_validation.csv")
    df_res.to_csv(out_csv_path, index=False)
    
    # Calculate Summary Statistics
    total_ext = len(results)
    correct_cnt = sum(1 for r in results if r["Result"] == "Correct")
    incorrect_cnt = total_ext - correct_cnt
    ext_acc = (correct_cnt / total_ext * 100.0) if total_ext > 0 else 0.0
    
    # Healthy & Unhealthy Recall
    h_total = sum(1 for r in results if r["Ground Truth"] == "healthy")
    h_correct = sum(1 for r in results if r["Ground Truth"] == "healthy" and r["Result"] == "Correct")
    healthy_recall = (h_correct / h_total * 100.0) if h_total > 0 else 0.0
    
    u_total = sum(1 for r in results if r["Ground Truth"] == "unhealthy")
    u_correct = sum(1 for r in results if r["Ground Truth"] == "unhealthy" and r["Result"] == "Correct")
    unhealthy_recall = (u_correct / u_total * 100.0) if u_total > 0 else 0.0
    
    # Confusion Matrix
    # Format: [[Healthy->Healthy, Healthy->Unhealthy], [Unhealthy->Healthy, Unhealthy->Unhealthy]]
    tn = h_correct
    fp = h_total - h_correct
    fn = u_total - u_correct
    tp = u_correct
    
    print("\n==================================================")
    print("EXTERNAL VALIDATION SUMMARY RESULTS")
    print("==================================================")
    print(f"Exact Model Path Used  : {model_abs_path}")
    print(f"External Sample Count  : {total_ext}")
    print(f"Correct Predictions    : {correct_cnt}")
    print(f"Incorrect Predictions  : {incorrect_cnt}")
    print(f"External Accuracy      : {ext_acc:.2f}%")
    print(f"Healthy Recall         : {healthy_recall:.2f}% ({h_correct}/{h_total})")
    print(f"Unhealthy Recall       : {unhealthy_recall:.2f}% ({u_correct}/{u_total})")
    print("\nCONFUSION MATRIX:")
    print("                     Predicted Healthy   Predicted Unhealthy")
    print(f"Actual Healthy               {tn:<19} {fp:<19}")
    print(f"Actual Unhealthy             {fn:<19} {tp:<19}")
    print("==================================================")
    
    # Generate Markdown Report
    report = []
    report.append("# Phase 2 External Validation & Spot-Check Report")
    report.append("\n**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*")
    report.append("\n**Evaluation Date**: August 17, 2026")
    report.append("\n---\n")
    
    report.append("## 1. Executive Summary & Verification Policy")
    report.append(f"- **Loaded Model Path**: `{model_abs_path}`")
    report.append(f"- **Loaded Scaler Path**: `{scaler_abs_path}`")
    report.append(f"- **Feature Specification**: 39 features in exact order from [model/phase2_health_feature_names.json](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/phase2_health_feature_names.json)")
    report.append("- **Decision Threshold**: `0.50` (Standard probability cutoff; strictly unmodified)")
    report.append("- **Non-Mutation Strict Enforcement**: Model weights, scaler, preprocessing, feature definitions, and thresholds remained **100% frozen**.")

    report.append("\n## 2. Per-Image External Predictions Table")
    report.append("| Filename | Ground Truth | Predicted Class | Healthy Prob | Unhealthy Prob | Confidence | Result |")
    report.append("|---|---|---|---|---|---|---|")
    for r in results:
        report.append(f"| `{r['Filename']}` | **{r['Ground Truth'].upper()}** | **{r['Predicted Class'].upper()}** | {r['Healthy Probability']:.4f} | {r['Unhealthy Probability']:.4f} | {r['Confidence']:.4f} | **{r['Result']}** |")

    report.append("\n## 3. External Summary Metrics")
    report.append("| Metric Name | Value | Percentage / Ratio |")
    report.append("|---|---|---|")
    report.append(f"| **External Sample Count** | `{total_ext}` | 100% |")
    report.append(f"| **Correct Predictions** | `{correct_cnt}` | {correct_cnt}/{total_ext} |")
    report.append(f"| **Incorrect Predictions** | `{incorrect_cnt}` | {incorrect_cnt}/{total_ext} |")
    report.append(f"| **External Accuracy** | `{ext_acc:.4f}` | **`{ext_acc:.2f}%`** |")
    report.append(f"| **Healthy Recall (Specificity)** | `{healthy_recall:.4f}` | **`{healthy_recall:.2f}%` ({h_correct}/{h_total})** |")
    report.append(f"| **Unhealthy Recall (Sensitivity)** | `{unhealthy_recall:.4f}` | **`{unhealthy_recall:.2f}%` ({u_correct}/{u_total})** |")

    report.append("\n## 4. External Confusion Matrix")
    report.append("```")
    report.append("                     Predicted Healthy   Predicted Unhealthy")
    report.append(f"Actual Healthy               {tn:<19} {fp:<19}")
    report.append(f"Actual Unhealthy             {fn:<19} {tp:<19}")
    report.append("```")

    report.append("\n## 5. Important Research Scope Disclaimer")
    report.append("> **DISCLAIMER**: This external spot-check evaluates model inference on new physical samples. High performance on a small external sample set confirms technical pipeline stability and feature extractor consistency, but does **NOT** constitute proof of 100% real-world field generalization.")
    
    content = "\n".join(report)
    out_md_path = os.path.join(BASE_DIR, "outputs", "PHASE2_EXTERNAL_VALIDATION_REPORT.md")
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    print(f"[OK] Saved CSV output to: {os.path.relpath(out_csv_path, BASE_DIR)}")
    print(f"[OK] Saved Report MD to: {os.path.relpath(out_md_path, BASE_DIR)}")

if __name__ == "__main__":
    main()
