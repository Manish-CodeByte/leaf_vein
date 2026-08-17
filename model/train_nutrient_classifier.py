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
TARGET_CLASSES = ["healthy", "nitrogen_deficient", "phosphorus_deficient", "potassium_deficient", "iron_deficient"]

def main():
    print("==================================================")
    print("PHASE 3 — TRAIN MULTICLASS NUTRIENT DEFICIENCY CLASSIFIER")
    print("==================================================")
    
    train_csv = os.path.join(BASE_DIR, "outputs", "nutrient_features_train.csv")
    val_csv   = os.path.join(BASE_DIR, "outputs", "nutrient_features_val.csv")
    
    if not os.path.exists(train_csv) or not os.path.exists(val_csv):
        print("[!] ERROR: Nutrient feature CSV files do not exist.")
        sys.exit(1)
        
    df_train = pd.read_csv(train_csv)
    df_val   = pd.read_csv(val_csv)
    
    print(f"Data Availability Check:")
    print(f"  Training Feature Rows   : {len(df_train)}")
    print(f"  Validation Feature Rows : {len(df_val)}")
    
    if len(df_train) == 0 or len(df_val) == 0:
        print("\n==================================================")
        print("SCIENTIFIC AUDIT & READINESS EVALUATION")
        print("==================================================")
        print("DECISION: MODEL TRAINING CANNOT START YET")
        print("\nREASONS:")
        print("  1. Zero physical nutrient-labelled leaf images currently exist in dataset/nutrient_development/.")
        print("  2. Training feature file outputs/nutrient_features_train.csv contains 0 data rows.")
        print("  3. Validation feature file outputs/nutrient_features_val.csv contains 0 data rows.")
        print("  4. Per scientific directives, existing healthy/pale/dried labels were NOT converted to N/P/K/Fe labels.")
        print("\nEXACT RECOMMENDED NEXT STEP:")
        print("  Collect physical leaf samples under controlled single-nutrient withholding treatments (-N, -P, -K, -Fe),")
        print("  populate images into dataset/nutrient_development/, log metadata.csv, and re-run feature compilation.")
        print("==================================================")
        sys.exit(0)
        
    # If physical training data exists, proceed with full training & validation pipeline
    all_feat_cols = [c for c in df_train.columns if c not in ["image_path", "plant_id", "leaf_id", "nutrient_condition", "treatment", "ground_truth_method"]]
    
    X_tr = df_train[all_feat_cols].values
    y_tr = df_train['nutrient_condition'].values
    
    X_va = df_val[all_feat_cols].values
    y_va = df_val['nutrient_condition'].values
    
    # Fit scaler ONLY on training data
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_va_scaled = scaler.transform(X_va)
    
    classifiers = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_SEED),
        "SVM (RBF)": SVC(kernel='rbf', C=1.0, probability=True, random_state=RANDOM_SEED)
    }
    
    best_f1 = -1.0
    best_clf_name = None
    best_model = None
    best_preds = None
    
    results = []
    
    for clf_name, clf in classifiers.items():
        clf.fit(X_tr_scaled, y_tr)
        preds = clf.predict(X_va_scaled)
        
        acc    = accuracy_score(y_va, preds)
        prec_m = precision_score(y_va, preds, average='macro', zero_division=0)
        rec_m  = recall_score(y_va, preds, average='macro', zero_division=0)
        f1_m   = f1_score(y_va, preds, average='macro', zero_division=0)
        
        results.append({
            "model": clf_name,
            "val_accuracy": acc,
            "val_precision_macro": prec_m,
            "val_recall_macro": rec_m,
            "val_f1_macro": f1_m
        })
        
        if f1_m > best_f1:
            best_f1 = f1_m
            best_clf_name = clf_name
            best_model = clf
            best_preds = preds
            
    # Save artifacts
    model_path  = os.path.join(BASE_DIR, "model", "best_nutrient_model.pkl")
    scaler_path = os.path.join(BASE_DIR, "model", "nutrient_scaler.pkl")
    names_path  = os.path.join(BASE_DIR, "model", "nutrient_feature_names.json")
    
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(names_path, "w") as f:
        json.dump(all_feat_cols, f, indent=2)
        
    print(f"\n[OK] Saved best nutrient model ({best_clf_name}) to: {os.path.relpath(model_path, BASE_DIR)}")
    print(f"[OK] Saved scaler to: {os.path.relpath(scaler_path, BASE_DIR)}")
    print(f"[OK] Saved feature names JSON to: {os.path.relpath(names_path, BASE_DIR)}")
    
    print("\n==================================================")
    print(f"SELECTED MODEL: {best_clf_name}")
    print(f"Validation Macro F1: {best_f1:.4f}")
    print("==================================================")

if __name__ == "__main__":
    main()
