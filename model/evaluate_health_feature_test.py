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
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

RANDOM_SEED = 42

def load_test_data():
    train_csv = os.path.join(BASE_DIR, "outputs", "health_features_train.csv")
    test_csv  = os.path.join(BASE_DIR, "outputs", "health_features_test.csv")
    
    df_train = pd.read_csv(train_csv)
    df_test  = pd.read_csv(test_csv)
    
    feature_cols = [c for c in df_train.columns if c not in ['image_path', 'label']]
    
    X_train = df_train[feature_cols].values
    y_train = df_train['label'].values
    
    X_test = df_test[feature_cols].values
    y_test = df_test['label'].values
    
    return df_train, df_test, feature_cols, X_train, y_train, X_test, y_test

def get_feature_subsets(feature_cols):
    shape_cols = [c for c in feature_cols if c.startswith("shape_")]
    colour_cols = [c for c in feature_cols if c.startswith("color_")]
    texture_cols = [c for c in feature_cols if c.startswith("texture_")]
    vein_cols = [c for c in feature_cols if c.startswith("vein_") or c.startswith("central_") or c.startswith("peripheral_")]
    discolor_cols = [c for c in feature_cols if c.endswith("_ratio")]
    
    cols_A = sorted(shape_cols + colour_cols + texture_cols)
    cols_B = sorted(shape_cols + colour_cols + texture_cols + vein_cols)
    cols_C = sorted(feature_cols)
    
    return {
        "Model_A": (cols_A, "Shape + Colour + Texture", 36),
        "Model_B": (cols_B, "Shape + Colour + Texture + Vein", 43),
        "Model_C": (cols_C, "Full 47 Features", 47)
    }

def save_confusion_matrix_plot(cm, classes, title, out_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, cbar=False)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    print("==================================================")
    print("STAGE 2 UNTOUCHED TEST SET EVALUATION")
    print("==================================================")
    
    df_train, df_test, feature_cols, X_train_raw, y_train, X_test_raw, y_test = load_test_data()
    
    classes = ["healthy", "pale", "dried"]
    
    # Check test set size
    test_counts = df_test['label'].value_counts().to_dict()
    print(f"Test Set Size Check:")
    print(f"  Healthy: {test_counts.get('healthy', 0)} (Target: 5)")
    print(f"  Pale   : {test_counts.get('pale', 0)} (Target: 5)")
    print(f"  Dried  : {test_counts.get('dried', 0)} (Target: 5)")
    print(f"  Total  : {len(df_test)} (Target: 15)")
    
    if len(df_test) != 15 or test_counts.get('healthy', 0) != 5 or test_counts.get('pale', 0) != 5 or test_counts.get('dried', 0) != 5:
        print("[!] ERROR: Discrepancy detected in test set size!")
        sys.exit(1)
        
    print("[OK] Test set size verified: exactly 15 images (5 per class).")
    
    subsets = get_feature_subsets(feature_cols)
    
    comp_rows = []
    pred_dict = {
        "image_path": df_test['image_path'].values,
        "true_class": y_test
    }
    
    out_dir = os.path.join(BASE_DIR, "outputs")
    
    for model_key, (cols, config_desc, feat_cnt) in subsets.items():
        sub_indices = [feature_cols.index(c) for c in cols]
        
        # Fit scaler ONLY on training data for this feature subset
        scaler = StandardScaler()
        X_tr_sub = scaler.fit_transform(X_train_raw[:, sub_indices])
        X_te_sub = scaler.transform(X_test_raw[:, sub_indices])
        
        # Train Random Forest baseline on training data with fixed seed
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_SEED)
        clf.fit(X_tr_sub, y_train)
        
        y_test_pred = clf.predict(X_te_sub)
        y_test_proba = clf.predict_proba(X_te_sub)
        confidences = np.max(y_test_proba, axis=1)
        
        acc = accuracy_score(y_test, y_test_pred)
        prec_m = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
        rec_m = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
        f1_m = f1_score(y_test, y_test_pred, average='macro', zero_division=0)
        
        rep_txt = classification_report(y_test, y_test_pred, target_names=classes, digits=4, zero_division=0)
        cm = confusion_matrix(y_test, y_test_pred, labels=classes)
        
        print(f"\n--------------------------------------------------")
        print(f"EVALUATION: {model_key} ({config_desc} - {feat_cnt} features)")
        print(f"--------------------------------------------------")
        print(f"Test Accuracy    : {acc:.4f} ({int(acc*len(y_test))}/{len(y_test)})")
        print(f"Macro Precision  : {prec_m:.4f}")
        print(f"Macro Recall     : {rec_m:.4f}")
        print(f"Macro F1-Score   : {f1_m:.4f}")
        print("\nClassification Report:")
        print(rep_txt)
        print("Confusion Matrix:")
        print(cm)
        
        # Save individual reports and CM plots
        report_file = os.path.join(out_dir, f"health_feature_test_{model_key}_report.txt")
        with open(report_file, "w") as f:
            f.write(f"EVALUATION REPORT FOR {model_key} ({config_desc})\n")
            f.write(f"Feature Count: {feat_cnt}\n")
            f.write(f"Test Accuracy: {acc:.4f}\n")
            f.write(f"Macro Precision: {prec_m:.4f}\n")
            f.write(f"Macro Recall: {rec_m:.4f}\n")
            f.write(f"Macro F1: {f1_m:.4f}\n\n")
            f.write(rep_txt)
            f.write("\nConfusion Matrix:\n")
            f.write(np.array2string(cm))
            
        cm_file = os.path.join(out_dir, f"health_feature_test_{model_key}_confusion_matrix.png")
        save_confusion_matrix_plot(cm, classes, f"Test Set Confusion Matrix ({model_key})", cm_file)
        
        comp_rows.append({
            "model": "RandomForest",
            "feature_configuration": f"{model_key} ({config_desc})",
            "test_accuracy": acc,
            "test_precision_macro": prec_m,
            "test_recall_macro": rec_m,
            "test_f1_macro": f1_m
        })
        
        pred_dict[f"{model_key}_prediction"] = y_test_pred
        pred_dict[f"{model_key}_confidence"] = np.round(confidences, 4)

    # Save Comparison CSV
    df_comp = pd.DataFrame(comp_rows)
    comp_csv = os.path.join(out_dir, "final_feature_model_test_comparison.csv")
    df_comp.to_csv(comp_csv, index=False)
    print(f"\n[OK] Final test comparison table saved to: {os.path.relpath(comp_csv, BASE_DIR)}")
    
    # Save Predictions CSV
    df_pred = pd.DataFrame(pred_dict)
    pred_csv = os.path.join(out_dir, "health_feature_test_predictions.csv")
    df_pred.to_csv(pred_csv, index=False)
    print(f"[OK] Itemized test predictions saved to: {os.path.relpath(pred_csv, BASE_DIR)}")
    
    # Analyze Vein Contribution
    acc_A = comp_rows[0]["test_accuracy"]
    acc_B = comp_rows[1]["test_accuracy"]
    acc_C = comp_rows[2]["test_accuracy"]
    
    print("\n==================================================")
    print("ANALYSIS OF VEIN ARCHITECTURE CONTRIBUTION ON TEST SET")
    print("==================================================")
    print(f"Model A (Shape + Colour + Texture)        : Test Accuracy = {acc_A*100:.2f}%")
    print(f"Model B (Shape + Colour + Texture + Vein) : Test Accuracy = {acc_B*100:.2f}%")
    print(f"Model C (Full 47 Features)                : Test Accuracy = {acc_C*100:.2f}%")
    
    if acc_B > acc_A:
        vein_status = "improves performance"
    elif acc_B < acc_A:
        vein_status = "decreases performance"
    else:
        vein_status = "unchanged"
        
    print(f"\nImpact of adding leaf vein architecture features: [{vein_status.upper()}]")
    print("==================================================")

if __name__ == "__main__":
    main()
