import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

TARGET_CLASSES = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]

def save_cm_plot(cm, classes, title, out_path):
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, cbar=False)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    print("==================================================")
    print("PHASE 3 — FINAL NUTRIENT CLASSIFIER TEST EVALUATION")
    print("==================================================")
    
    test_csv_path = os.path.join(BASE_DIR, "outputs", "nutrient_features_test.csv")
    model_path    = os.path.join(BASE_DIR, "model", "best_nutrient_model.pkl")
    scaler_path   = os.path.join(BASE_DIR, "model", "nutrient_scaler.pkl")
    names_path    = os.path.join(BASE_DIR, "model", "nutrient_feature_names.json")
    
    if not os.path.exists(test_csv_path):
        print("[!] ERROR: outputs/nutrient_features_test.csv does not exist.")
        sys.exit(1)
        
    df_test = pd.read_csv(test_csv_path)
    print(f"Test Set Row Count: {len(df_test)}")
    
    if len(df_test) == 0 or not os.path.exists(model_path):
        print("\n==================================================")
        print("SCIENTIFIC TEST EVALUATION STATUS")
        print("==================================================")
        print("DECISION: TEST EVALUATION CANNOT BE COMPLETED YET")
        print("\nREASONS:")
        print("  1. outputs/nutrient_features_test.csv contains 0 data rows.")
        print("  2. Zero physical nutrient-labelled test images currently exist in dataset/nutrient_development/.")
        print("  3. No trained nutrient model model/best_nutrient_model.pkl exists due to lack of ground-truth data.")
        
        # Save empty output artifacts for structural completeness
        df_preds = pd.DataFrame(columns=["image_path", "plant_id", "leaf_id", "true_class", "predicted_class", "confidence", "is_correct"])
        preds_csv_path = os.path.join(BASE_DIR, "outputs", "nutrient_test_predictions.csv")
        df_preds.to_csv(preds_csv_path, index=False)
        print(f"\n[OK] Created placeholder test predictions CSV: {os.path.relpath(preds_csv_path, BASE_DIR)}")
        
        rpt_txt_path = os.path.join(BASE_DIR, "outputs", "nutrient_test_report.txt")
        with open(rpt_txt_path, "w") as f:
            f.write("==================================================\n")
            f.write("PHASE 3 — NUTRIENT CLASSIFIER TEST EVALUATION REPORT\n")
            f.write("==================================================\n\n")
            f.write("STATUS: CANNOT BE COMPLETED YET (0 PHYSICAL TEST IMAGES AVAILABLE)\n")
            f.write("Reason: Awaiting real nutrient-labelled physical leaf photos in dataset/nutrient_development/.\n")
            f.write("==================================================\n")
        print(f"[OK] Created placeholder test report TXT: {os.path.relpath(rpt_txt_path, BASE_DIR)}")
        
        cm_plot_path = os.path.join(BASE_DIR, "outputs", "nutrient_test_confusion_matrix.png")
        empty_cm = np.zeros((5, 5), dtype=int)
        save_cm_plot(empty_cm, TARGET_CLASSES, "Phase 3 Nutrient Test CM (0 Data Rows)", cm_plot_path)
        print(f"[OK] Created placeholder test confusion matrix plot: {os.path.relpath(cm_plot_path, BASE_DIR)}")
        
        print("==================================================")
        sys.exit(0)
        
    # If physical test data and model exist, perform full evaluation
    model   = joblib.load(model_path)
    scaler  = joblib.load(scaler_path)
    with open(names_path, "r") as f:
        feat_cols = json.load(f)
        
    X_test = df_test[feat_cols].values
    y_true = df_test['nutrient_condition'].values
    
    X_test_scaled = scaler.transform(X_test)
    preds = model.predict(X_test_scaled)
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test_scaled)
        max_confs = [round(float(np.max(p)), 4) for p in probs]
    else:
        max_confs = [None] * len(preds)
        
    acc    = accuracy_score(y_true, preds)
    prec_m = precision_score(y_true, preds, average='macro', zero_division=0)
    rec_m  = recall_score(y_true, preds, average='macro', zero_division=0)
    f1_m   = f1_score(y_true, preds, average='macro', zero_division=0)
    
    cm = confusion_matrix(y_true, preds, labels=TARGET_CLASSES)
    
    print("\n--------------------------------------------------")
    print("PHASE 3 NUTRIENT CLASSIFIER TEST METRICS")
    print("--------------------------------------------------")
    print(f"Overall Accuracy : {acc*100:.2f}%")
    print(f"Macro Precision  : {prec_m:.4f}")
    print(f"Macro Recall     : {rec_m:.4f}")
    print(f"Macro F1-Score   : {f1_m:.4f}")

if __name__ == "__main__":
    main()
