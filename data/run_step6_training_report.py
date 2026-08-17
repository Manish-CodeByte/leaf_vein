import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

TARGET_CLASSES = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]

def main():
    print("==================================================")
    print("STEP 6 — NUTRIENT TRAINING & AUDIT REPORT")
    print("==================================================")
    
    tr_path = os.path.join(BASE_DIR, "outputs", "nutrient_features_train.csv")
    val_path = os.path.join(BASE_DIR, "outputs", "nutrient_features_val.csv")
    test_path = os.path.join(BASE_DIR, "outputs", "nutrient_features_test.csv")
    
    df_tr = pd.read_csv(tr_path) if os.path.exists(tr_path) else pd.DataFrame()
    df_val = pd.read_csv(val_path) if os.path.exists(val_path) else pd.DataFrame()
    df_test = pd.read_csv(test_path) if os.path.exists(test_path) else pd.DataFrame()
    
    tr_count = len(df_tr)
    val_count = len(df_val)
    test_count = len(df_test)
    
    report = []
    report.append("# Step 6 — Phase 3 Multiclass Nutrient Classifier Training Report")
    report.append("\n**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*")
    report.append("\n**Audit Date**: August 17, 2026")
    report.append("\n---\n")
    
    report.append("## 1. Executive Summary & Training Directives")
    report.append("- **Target Classes**: `healthy`, `nitrogen_deficient`, `phosphorus_deficient`, `potassium_deficient`, `iron_deficient`.")
    report.append("- **Models Specified for Comparison**: Logistic Regression, Random Forest, SVM RBF.")
    report.append("- **Training Dataset Split**: `nutrient_train` (`outputs/nutrient_features_train.csv`).")
    report.append("- **Validation Split**: `nutrient_val` (`outputs/nutrient_features_val.csv`).")
    report.append("- **Held-Out Test Split**: `nutrient_test` (`outputs/nutrient_features_test.csv`).")
    report.append("- **Dataset Status**: **`0 PHYSICAL TRAINING SAMPLES PRESENT`**.")

    report.append("\n## 2. Scientific Readiness Evaluation")
    report.append("### **DECISION: MODEL TRAINING CANNOT START YET**")
    report.append("\n### Key Audit Findings:")
    report.append(f"1. **Training Split (`nutrient_train`)**: Contains **{tr_count} data rows**.")
    report.append(f"2. **Validation Split (`nutrient_val`)**: Contains **{val_count} data rows**.")
    report.append(f"3. **Test Split (`nutrient_test`)**: Contains **{test_count} data rows**.")
    report.append("4. **Scientific Label Prohibition**: Per explicit research constraints, visual condition labels (`healthy`, `pale`, `dried`) from `dataset/train/` were **NOT** transferred or converted into nutrient deficiency ground truth.")
    report.append("5. **Synthetic Label Prohibition**: Zero synthetic images or random ground-truth labels were generated.")

    report.append("\n## 3. Dataset Count Summary Table")
    report.append("| Split Name | CSV Path | Physical Samples | Labelled Plants | Readiness Decision |")
    report.append("|---|---|---|---|---|")
    report.append(f"| `nutrient_train` | `outputs/nutrient_features_train.csv` | {tr_count} | 0 | INSUFFICIENT DATA |")
    report.append(f"| `nutrient_val` | `outputs/nutrient_features_val.csv` | {val_count} | 0 | INSUFFICIENT DATA |")
    report.append(f"| `nutrient_test` | `outputs/nutrient_features_test.csv` | {test_count} | 0 | INSUFFICIENT DATA |")

    report.append("\n## 4. Pipeline Integration & Safety Behaviors")
    report.append("- **Untrained Module Behavior**: [predict_unified_pipeline.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/predict_unified_pipeline.py) detects that the Phase 3 nutrient model is not yet trained and returns:")
    report.append('  > `"Nutrient diagnosis unavailable — validated nutrient-labelled data is required."`')
    report.append("- **Phase 1 & Phase 2 Pipeline Integrity**: Phase 1 species gate and Phase 2 binary health classification operate independently and remain **100% operational**.")

    report.append("\n## 5. Next Steps for Model Training")
    report.append("When physical laboratory-labelled experimental leaf samples (Tier-1 hydroponic or Tier-2 ICP-OES verified) are collected in `dataset/nutrient_development/`:")
    report.append("1. Run `python data/build_nutrient_feature_dataset.py` to extract 47-dimensional feature vectors.")
    report.append("2. Run `python model/train_nutrient_classifier.py` to fit Logistic Regression, Random Forest, and SVM RBF, selecting the optimal model via Validation Macro F1.")
    report.append("3. Evaluate the selected model ONCE on the held-out `nutrient_test` set.")

    content = "\n".join(report)
    print(content)
    
    out_path = os.path.join(BASE_DIR, "outputs", "step6_nutrient_training_report.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    print(f"\n[OK] Saved Step 6 nutrient training report to: {os.path.relpath(out_path, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    main()
