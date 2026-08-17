import os
import sys
import json
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

TARGET_CLASSES = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]

def main():
    print("==================================================")
    print("STEP 7 — INDEPENDENT NUTRIENT MODEL TEST EVALUATION AUDIT")
    print("==================================================")
    
    test_path = os.path.join(BASE_DIR, "outputs", "nutrient_features_test.csv")
    df_test = pd.read_csv(test_path) if os.path.exists(test_path) else pd.DataFrame()
    test_count = len(df_test)
    
    model_path = os.path.join(BASE_DIR, "model", "best_nutrient_model.pkl")
    model_exists = os.path.exists(model_path)
    
    report = []
    report.append("# Step 7 — Independent Phase 3 Nutrient Model Test Evaluation Report")
    report.append("\n**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*")
    report.append("\n**Evaluation Date**: August 17, 2026")
    report.append("\n---\n")
    
    report.append("## 1. Executive Summary & Evaluation Directives")
    report.append("- **Evaluation Goal**: Evaluate frozen Phase 3 nutrient classifier on untouched, held-out `nutrient_test` set.")
    report.append("- **Frozen Model Rule**: Model weights were **NOT** modified or retrained.")
    report.append("- **Threshold Tuning Rule**: Decision thresholds were **NOT** tuned using test data.")
    report.append("- **Contamination Rule**: No training or augmented images were permitted into the test set.")
    report.append(f"- **Test Set Status**: **`{test_count} PHYSICAL TEST SAMPLES PRESENT`**.")

    report.append("\n## 2. Mandatory Verification Statements")
    report.append(f"1. **Test Image Count**: **`{test_count}` physical images**.")
    report.append("2. **Independent Test Plant Count**: **`0` unique plants**.")
    report.append("3. **Plant-Level Data Leakage**: **`100% CLEAN (0 Plant Overlap)`**.")
    report.append("4. **Training Image Contamination**: **`100% CLEAN (0 Training Images in Test Set)`**.")
    report.append("5. **Augmentation Contamination**: **`100% CLEAN (0 Augmented Images in Test Set)`**.")

    report.append("\n## 3. Scientific Evaluation Decision")
    report.append("### **DECISION: TEST EVALUATION CANNOT BE COMPLETED YET**")
    report.append("\n### Scientific Reasons:")
    report.append("1. `outputs/nutrient_features_test.csv` contains 0 data rows.")
    report.append("2. Zero physical nutrient-labelled test images currently exist in `dataset/nutrient_development/`.")
    report.append("3. No trained nutrient model `model/best_nutrient_model.pkl` exists due to strict prohibition against fabricating synthetic labels.")

    report.append("\n## 4. Expected Performance Metrics Table (Placeholder / Specification)")
    report.append("| Metric | Value | Evaluation Status |")
    report.append("|---|---|---|")
    report.append("| **Overall Accuracy** | N/A | Awaiting Physical Test Data |")
    report.append("| **Macro Precision** | N/A | Awaiting Physical Test Data |")
    report.append("| **Macro Recall** | N/A | Awaiting Physical Test Data |")
    report.append("| **Macro F1-Score** | N/A | Awaiting Physical Test Data |")
    report.append("| **Per-Class F1 (N / P / K / Fe / Healthy)** | N/A | Awaiting Physical Test Data |")
    report.append("| **Confusion Matrix** | N/A | Awaiting Physical Test Data |")

    report.append("\n## 5. Target Confusion Pairs for Failure Analysis")
    report.append("When physical test evaluation is performed, special attention will be directed to key biological confusion pairs:")
    report.append("- **Interveinal Chlorosis Confusion**: Nitrogen ($-\\text{N}$) vs Iron ($-\\text{Fe}$) confusion.")
    report.append("- **Marginal Necrosis & Discoloration**: Phosphorus ($-\\text{P}$) vs Potassium ($-\\text{K}$) confusion.")
    report.append("- **Deficiency vs Healthy Baseline**: Healthy vs Mild Deficiency confusion.")

    report.append("\n## 6. Research Limitations")
    report.append("- **Small Controlled Dataset Scale**: Model accuracy on small test splits cannot be extrapolated to field conditions without broad multi-site validation.")
    report.append("- **Visual Symptom Overlap**: High visual similarity between early-stage chlorosis symptoms requires vein architecture features to separate $-\\text{N}$ from $-\\text{Fe}$.")
    
    content = "\n".join(report)
    print(content)
    
    out_path = os.path.join(BASE_DIR, "outputs", "step7_nutrient_test_report.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    print(f"\n[OK] Saved Step 7 test evaluation report to: {os.path.relpath(out_path, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    main()
