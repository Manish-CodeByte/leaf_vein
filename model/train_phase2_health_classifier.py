import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

RANDOM_SEED = 42

def save_cm_plot(cm, classes, title, out_path):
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
    print("PHASE 2 — TRAIN BINARY HEALTH CLASSIFIER (HEALTHY VS UNHEALTHY)")
    print("==================================================")
    
    train_csv = os.path.join(BASE_DIR, "outputs", "phase2_health_features_train.csv")
    val_csv   = os.path.join(BASE_DIR, "outputs", "phase2_health_features_val.csv")
    
    if not os.path.exists(train_csv) or not os.path.exists(val_csv):
        print("[!] ERROR: Phase 2 feature CSVs missing!")
        sys.exit(1)
        
    df_train = pd.read_csv(train_csv)
    df_val   = pd.read_csv(val_csv)
    
    print(f"Dataset Rows Loaded:")
    print(f"  Training Split   : {len(df_train)} rows ({len(df_train[df_train['binary_label']=='healthy'])} Healthy, {len(df_train[df_train['binary_label']=='unhealthy'])} Unhealthy)")
    print(f"  Validation Split : {len(df_val)} rows ({len(df_val[df_val['binary_label']=='healthy'])} Healthy, {len(df_val[df_val['binary_label']=='unhealthy'])} Unhealthy)")
    
    all_feature_cols = [c for c in df_train.columns if c not in ["image_path", "binary_label"]]
    print(f"Total Available Features: {len(all_feature_cols)}")
    
    # Feature Configurations for Ablation
    feat_configs = {
        "Model A (Shape+Colour+Texture)": [c for c in all_feature_cols if not c.startswith("vein_") and not c.startswith("discoloration_") and not c in ["green_area_ratio", "yellow_area_ratio", "brown_area_ratio", "chlorosis_ratio"]],
        "Model B (Shape+Colour+Texture+Vein)": [c for c in all_feature_cols if not c.startswith("discoloration_") and not c in ["green_area_ratio", "yellow_area_ratio", "brown_area_ratio", "chlorosis_ratio"]],
        "Model C (Full 47 Features)": all_feature_cols
    }
    
    classifiers = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_SEED),
        "SVM (RBF)": SVC(kernel='rbf', C=1.0, probability=True, random_state=RANDOM_SEED)
    }
    
    classes = ["healthy", "unhealthy"]
    results = []
    trained_artifacts = {}
    
    best_val_macro_f1 = -1.0
    best_combo_key = None
    
    for cfg_name, feat_cols in feat_configs.items():
        X_tr = df_train[feat_cols].values
        y_tr = df_train['binary_label'].values
        
        X_va = df_val[feat_cols].values
        y_va = df_val['binary_label'].values
        
        # Fit scaler ONLY on X_tr
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_va_scaled = scaler.transform(X_va)
        
        for clf_name, clf_obj in classifiers.items():
            combo_key = f"{clf_name} | {cfg_name}"
            
            # Clone/Fit model
            clf = type(clf_obj)(**clf_obj.get_params())
            clf.fit(X_tr_scaled, y_tr)
            
            # Predict on Validation
            preds_va = clf.predict(X_va_scaled)
            
            acc = accuracy_score(y_va, preds_va)
            prec_m = precision_score(y_va, preds_va, average='macro', zero_division=0)
            rec_m  = recall_score(y_va, preds_va, average='macro', zero_division=0)
            f1_m   = f1_score(y_va, preds_va, average='macro', zero_division=0)
            
            cm = confusion_matrix(y_va, preds_va, labels=classes)
            
            results.append({
                "model": clf_name,
                "feature_configuration": cfg_name,
                "feature_count": len(feat_cols),
                "val_accuracy": acc,
                "val_precision_macro": prec_m,
                "val_recall_macro": rec_m,
                "val_f1_macro": f1_m
            })
            
            trained_artifacts[combo_key] = {
                "model": clf,
                "scaler": scaler,
                "feature_names": feat_cols,
                "cm": cm,
                "report": classification_report(y_va, preds_va, target_names=classes, digits=4, zero_division=0),
                "metrics": {"acc": acc, "prec": prec_m, "rec": rec_m, "f1": f1_m}
            }
            
            if f1_m > best_val_macro_f1:
                best_val_macro_f1 = f1_m
                best_combo_key = combo_key
                
    df_results = pd.DataFrame(results).sort_values(by="val_f1_macro", ascending=False).reset_index(drop=True)
    comp_csv = os.path.join(BASE_DIR, "outputs", "phase2_model_comparison.csv")
    df_results.to_csv(comp_csv, index=False)
    print(f"\n[OK] Saved model comparison CSV to: {os.path.relpath(comp_csv, BASE_DIR)}")
    
    print("\n--------------------------------------------------")
    print("MODEL VALIDATION ABLATION COMPARISON")
    print("--------------------------------------------------")
    print(df_results.to_string(index=False))
    
    # Save Best Model Artifacts
    best_art = trained_artifacts[best_combo_key]
    best_model = best_art["model"]
    best_scaler = best_art["scaler"]
    best_feat_names = best_art["feature_names"]
    best_cm = best_art["cm"]
    best_rpt = best_art["report"]
    
    model_save_path  = os.path.join(BASE_DIR, "model", "best_phase2_health_model.pkl")
    scaler_save_path = os.path.join(BASE_DIR, "model", "phase2_health_scaler.pkl")
    names_save_path  = os.path.join(BASE_DIR, "model", "phase2_health_feature_names.json")
    
    joblib.dump(best_model, model_save_path)
    joblib.dump(best_scaler, scaler_save_path)
    with open(names_save_path, "w") as f:
        json.dump(best_feat_names, f, indent=2)
        
    print(f"\n[OK] Saved best Phase 2 model to: {os.path.relpath(model_save_path, BASE_DIR)}")
    print(f"[OK] Saved scaler artifact to    : {os.path.relpath(scaler_save_path, BASE_DIR)}")
    print(f"[OK] Saved feature names JSON to : {os.path.relpath(names_save_path, BASE_DIR)}")
    
    # Save Confusion Matrix Plot
    cm_plot_path = os.path.join(BASE_DIR, "outputs", "phase2_validation_confusion_matrix.png")
    save_cm_plot(best_cm, classes, f"Phase 2 Validation CM ({best_combo_key})", cm_plot_path)
    print(f"[OK] Saved validation confusion matrix plot to: {os.path.relpath(cm_plot_path, BASE_DIR)}")
    
    # Save Training Report TXT
    rpt_path = os.path.join(BASE_DIR, "outputs", "phase2_training_report.txt")
    with open(rpt_path, "w") as f:
        f.write("==================================================\n")
        f.write("PHASE 2 — BINARY HEALTH CLASSIFIER TRAINING REPORT\n")
        f.write("==================================================\n\n")
        f.write(f"SELECTED BEST MODEL KEY : {best_combo_key}\n")
        f.write(f"SELECTED FEATURE COUNT  : {len(best_feat_names)} features\n")
        f.write(f"VAL ACCURACY            : {best_art['metrics']['acc']*100:.2f}%\n")
        f.write(f"VAL MACRO PRECISION     : {best_art['metrics']['prec']:.4f}\n")
        f.write(f"VAL MACRO RECALL        : {best_art['metrics']['rec']:.4f}\n")
        f.write(f"VAL MACRO F1-SCORE      : {best_art['metrics']['f1']:.4f}\n\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write(best_rpt)
        f.write("\nCONFUSION MATRIX:\n")
        f.write(np.array2string(best_cm))
        f.write("\n\n==================================================\n")
        
    print(f"[OK] Saved training report TXT to: {os.path.relpath(rpt_path, BASE_DIR)}")
    
    print("\n==================================================")
    print("SELECTED MODEL & VALIDATION RESULTS SUMMARY")
    print("==================================================")
    print(f"Selected Configuration        : {best_combo_key}")
    print(f"Validation Macro F1           : {best_art['metrics']['f1']:.4f}")
    print(f"Validation Accuracy           : {best_art['metrics']['acc']*100:.2f}% ({int(best_art['metrics']['acc']*len(df_val))}/{len(df_val)})")
    print(f"Note on Validation Set Size   : Validation set contains 12 images (4 Healthy, 8 Unhealthy).")
    print(f"Test Set Evaluation Status    : UNTOUCHED (Test set evaluation pending explicit prompt).")
    print("==================================================")

if __name__ == "__main__":
    main()
