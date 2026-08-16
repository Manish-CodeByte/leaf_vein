import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

RANDOM_SEED = 42

def load_data():
    train_csv = os.path.join(BASE_DIR, "outputs", "health_features_train.csv")
    val_csv   = os.path.join(BASE_DIR, "outputs", "health_features_val.csv")
    test_csv  = os.path.join(BASE_DIR, "outputs", "health_features_test.csv")
    
    df_train = pd.read_csv(train_csv)
    df_val   = pd.read_csv(val_csv)
    df_test  = pd.read_csv(test_csv)
    
    feature_cols = [c for c in df_train.columns if c not in ['image_path', 'label']]
    
    X_train = df_train[feature_cols].values
    y_train = df_train['label'].values
    
    X_val = df_val[feature_cols].values
    y_val = df_val['label'].values
    
    X_test = df_test[feature_cols].values
    y_test = df_test['label'].values
    
    return df_train, df_val, df_test, feature_cols, X_train, y_train, X_val, y_val, X_test, y_test

def get_feature_subsets(feature_cols):
    shape_cols = [c for c in feature_cols if c.startswith("shape_")]
    colour_cols = [c for c in feature_cols if c.startswith("color_")]
    texture_cols = [c for c in feature_cols if c.startswith("texture_")]
    vein_cols = [c for c in feature_cols if c.startswith("vein_") or c.startswith("central_") or c.startswith("peripheral_")]
    discolor_cols = [c for c in feature_cols if c.endswith("_ratio")]
    
    # Model A: Shape + Colour + Texture (36 features)
    cols_A = sorted(shape_cols + colour_cols + texture_cols)
    # Model B: Shape + Colour + Texture + Vein Architecture (43 features)
    cols_B = sorted(shape_cols + colour_cols + texture_cols + vein_cols)
    # Model C: Shape + Colour + Texture + Vein Architecture + Discoloration (47 features)
    cols_C = sorted(feature_cols)
    
    return {
        "Model_A (Shape+Colour+Texture)": cols_A,
        "Model_B (Shape+Colour+Texture+Vein)": cols_B,
        "Model_C (Full 47 Features)": cols_C
    }, {
        "Shape": shape_cols,
        "Colour": colour_cols,
        "Texture": texture_cols,
        "Vein Architecture": vein_cols,
        "Discoloration": discolor_cols
    }

def train_and_evaluate():
    print("==================================================")
    print("STAGE 2 FEATURE-BASED HEALTH CLASSIFIER TRAINING")
    print("==================================================")
    print(f"Python Version       : {sys.version.split()[0]}")
    print(f"scikit-learn Version : {sklearn.__version__}")
    print(f"Random Seed          : {RANDOM_SEED}")
    
    df_train, df_val, df_test, feature_cols, X_train_raw, y_train, X_val_raw, y_val, X_test_raw, y_test = load_data()
    
    print(f"Training samples     : {len(y_train)} (Healthy: {sum(y_train=='healthy')}, Pale: {sum(y_train=='pale')}, Dried: {sum(y_train=='dried')})")
    print(f"Validation samples   : {len(y_val)} (Healthy: {sum(y_val=='healthy')}, Pale: {sum(y_val=='pale')}, Dried: {sum(y_val=='dried')})")
    print(f"Total Features Count : {len(feature_cols)}")
    
    feature_subsets, group_mapping = get_feature_subsets(feature_cols)
    
    comparison_rows = []
    trained_models = {}
    
    # Evaluate across Classifiers and Feature Configurations using ONLY Validation Set
    classifiers = {
        "RandomForest": lambda: RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_SEED),
        "SVM_RBF": lambda: SVC(kernel='rbf', C=1.0, probability=True, random_state=RANDOM_SEED),
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    }
    
    for config_name, sub_cols in feature_subsets.items():
        sub_indices = [feature_cols.index(c) for c in sub_cols]
        
        # Fit scaler ONLY on X_train subset
        scaler_sub = StandardScaler()
        X_tr_sub = scaler_sub.fit_transform(X_train_raw[:, sub_indices])
        X_va_sub = scaler_sub.transform(X_val_raw[:, sub_indices])
        
        for clf_name, clf_builder in classifiers.items():
            model = clf_builder()
            model.fit(X_tr_sub, y_train)
            
            y_val_pred = model.predict(X_va_sub)
            
            acc = accuracy_score(y_val, y_val_pred)
            prec_m = precision_score(y_val, y_val_pred, average='macro', zero_division=0)
            rec_m = recall_score(y_val, y_val_pred, average='macro', zero_division=0)
            f1_m = f1_score(y_val, y_val_pred, average='macro', zero_division=0)
            
            combo_key = f"{clf_name}___{config_name}"
            trained_models[combo_key] = {
                "model": model,
                "scaler": scaler_sub,
                "cols": sub_cols,
                "f1_macro": f1_m,
                "accuracy": acc
            }
            
            comparison_rows.append({
                "model": clf_name,
                "feature_configuration": config_name,
                "feature_count": len(sub_cols),
                "accuracy": acc,
                "precision_macro": prec_m,
                "recall_macro": rec_m,
                "f1_macro": f1_m
            })
            
    df_comp = pd.DataFrame(comparison_rows)
    df_comp = df_comp.sort_values(by=["f1_macro", "accuracy"], ascending=False).reset_index(drop=True)
    
    out_comp_path = os.path.join(BASE_DIR, "outputs", "health_feature_model_comparison.csv")
    df_comp.to_csv(out_comp_path, index=False)
    print(f"\n[OK] Validation comparison saved to {os.path.relpath(out_comp_path, BASE_DIR)}")
    
    print("\n--- VALIDATION MODEL COMPARISON TABLE ---")
    print(df_comp.to_string(index=False))
    
    # Best Model Selection based ONLY on Validation F1 Macro
    best_row = df_comp.iloc[0]
    best_combo_key = f"{best_row['model']}___{best_row['feature_configuration']}"
    best_entry = trained_models[best_combo_key]
    
    best_model = best_entry["model"]
    best_scaler = best_entry["scaler"]
    best_cols = best_entry["cols"]
    
    print(f"\n==================================================")
    print("BEST MODEL SELECTED (BASED ON VALIDATION SET)")
    print("==================================================")
    print(f"Selected Model         : {best_row['model']}")
    print(f"Feature Configuration  : {best_row['feature_configuration']}")
    print(f"Feature Count          : {best_row['feature_count']}")
    print(f"Validation Accuracy    : {best_row['accuracy']:.4f}")
    print(f"Validation Macro F1    : {best_row['f1_macro']:.4f}")
    
    # Save Best Model Artifacts
    best_model_path  = os.path.join(BASE_DIR, "model", "best_health_feature_model.pkl")
    best_scaler_path = os.path.join(BASE_DIR, "model", "health_feature_scaler.pkl")
    best_names_path  = os.path.join(BASE_DIR, "model", "health_feature_names.json")
    
    joblib.dump(best_model, best_model_path)
    joblib.dump(best_scaler, best_scaler_path)
    with open(best_names_path, "w") as f:
        json.dump(best_cols, f, indent=2)
        
    print(f"\n[OK] Best model saved to: {os.path.relpath(best_model_path, BASE_DIR)}")
    print(f"[OK] Scaler saved to    : {os.path.relpath(best_scaler_path, BASE_DIR)}")
    print(f"[OK] Feature names saved: {os.path.relpath(best_names_path, BASE_DIR)}")
    
    # Feature Importance Analysis for Random Forest on Full Feature Set
    rf_full_key = "RandomForest___Model_C (Full 47 Features)"
    rf_full_model = trained_models[rf_full_key]["model"]
    
    importances = rf_full_model.feature_importances_
    cols_full = trained_models[rf_full_key]["cols"]
    
    df_imp = pd.DataFrame({
        "feature": cols_full,
        "importance": importances
    }).sort_values(by="importance", ascending=False).reset_index(drop=True)
    
    out_imp_path = os.path.join(BASE_DIR, "outputs", "feature_importance.csv")
    df_imp.to_csv(out_imp_path, index=False)
    print(f"[OK] Feature importances saved to: {os.path.relpath(out_imp_path, BASE_DIR)}")
    
    print("\n--- TOP 10 INDIVIDUAL FEATURE IMPORTANCES (Random Forest Full Set) ---")
    print(df_imp.head(10).to_string(index=False))
    
    # Grouped Feature Importance Analysis
    grouped_importance = {}
    for group_name, g_cols in group_mapping.items():
        g_imp = df_imp[df_imp["feature"].isin(g_cols)]["importance"].sum()
        grouped_importance[group_name] = float(g_imp)
        
    df_grp_imp = pd.DataFrame([
        {"group": grp, "total_importance": imp, "feature_count": len(group_mapping[grp])}
        for grp, imp in sorted(grouped_importance.items(), key=lambda x: x[1], reverse=True)
    ])
    
    print("\n--- GROUPED FEATURE IMPORTANCE BREAKDOWN ---")
    print(df_grp_imp.to_string(index=False))
    
    print("\n==================================================")
    print("STAGE 2 MODEL TRAINING & SELECTION COMPLETED SUCCESSFULLY!")
    print("Note: Test set remains isolated and untouched.")
    print("==================================================")

if __name__ == "__main__":
    train_and_evaluate()
