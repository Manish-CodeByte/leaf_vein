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

from Identification.identify import identify_species
from Identification.Features.health_feature_extractor import extract_all_health_features

RANDOM_SEED = 42

def load_train_features():
    train_csv = os.path.join(BASE_DIR, "outputs", "health_features_train.csv")
    df_train = pd.read_csv(train_csv)
    feature_cols = [c for c in df_train.columns if c not in ['image_path', 'label']]
    
    X_train = df_train[feature_cols].values
    y_train = df_train['label'].values
    
    return df_train, feature_cols, X_train, y_train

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
    print("STAGE 2 INDEPENDENT REAL-WORLD GENERALIZATION TEST")
    print("==================================================")
    
    gt_csv_path = os.path.join(BASE_DIR, "dataset", "real_world_ground_truth.csv")
    if not os.path.exists(gt_csv_path):
        print(f"[!] ERROR: Ground truth CSV missing at {gt_csv_path}")
        sys.exit(1)
        
    df_gt = pd.read_csv(gt_csv_path)
    print(f"\nReal-World Dataset Size: {len(df_gt)} images")
    
    # Target label mapping for evaluation
    # If true_species == 'non_hibiscus', ground_truth = 'non_hibiscus'
    # Else ground_truth = true_health ('healthy', 'pale', 'dried')
    df_gt['ground_truth'] = df_gt.apply(
        lambda r: 'non_hibiscus' if str(r['true_species']).strip().lower() == 'non_hibiscus' else str(r['true_health']).strip().lower(),
        axis=1
    )
    
    class_dist = df_gt['ground_truth'].value_counts().to_dict()
    print("Class Distribution:")
    for k, v in class_dist.items():
        print(f"  {k}: {v}")
        
    # Fit models for A, B, and C on training data only
    df_train, feature_cols, X_train_raw, y_train = load_train_features()
    subsets = get_feature_subsets(feature_cols)
    
    models = {}
    scalers = {}
    
    for m_key, (cols, desc, cnt) in subsets.items():
        sub_indices = [feature_cols.index(c) for c in cols]
        scaler = StandardScaler()
        X_tr_sub = scaler.fit_transform(X_train_raw[:, sub_indices])
        
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_SEED)
        clf.fit(X_tr_sub, y_train)
        
        models[m_key] = clf
        scalers[m_key] = scaler
        
    # Execute BLIND TWO-STAGE INFERENCE on all real-world images
    results = []
    
    print("\n--------------------------------------------------")
    print("RUNNING BLIND TWO-STAGE INFERENCE ON REAL-WORLD TEST SET")
    print("--------------------------------------------------")
    
    for idx, row in df_gt.iterrows():
        img_rel_path = row['image_path']
        img_full_path = os.path.join(BASE_DIR, img_rel_path)
        gt_label = row['ground_truth']
        true_species = row['true_species']
        
        if not os.path.exists(img_full_path):
            print(f"[!] Warning: Missing image {img_full_path}")
            continue
            
        # Step 1: Stage 1 Species Gate
        is_hibiscus, stage1_conf, stage1_msg = identify_species(img_full_path)
        
        res_entry = {
            "image_path": img_rel_path,
            "true_species": true_species,
            "ground_truth": gt_label,
            "stage1_prediction": "hibiscus" if is_hibiscus else "non_hibiscus",
            "stage1_confidence": round(float(stage1_conf), 4)
        }
        
        if not is_hibiscus:
            # Stage 1 REJECTED -> Bypasses Stage 2
            for m_key in ["Model_A", "Model_B", "Model_C"]:
                res_entry[f"{m_key}_prediction"] = "non_hibiscus"
                res_entry[f"{m_key}_confidence"] = None
        else:
            # Stage 1 ACCEPTED -> Proceed to Stage 2
            grouped_dict, vector, feat_names = extract_all_health_features(img_full_path)
            
            if vector is None:
                # Fallback if feature extraction fails
                for m_key in ["Model_A", "Model_B", "Model_C"]:
                    res_entry[f"{m_key}_prediction"] = "non_hibiscus"
                    res_entry[f"{m_key}_confidence"] = None
            else:
                for m_key, (cols, desc, cnt) in subsets.items():
                    sub_indices = [feature_cols.index(c) for c in cols]
                    vec_sub = vector[sub_indices].reshape(1, -1)
                    vec_sub_scaled = scalers[m_key].transform(vec_sub)
                    
                    pred_class = models[m_key].predict(vec_sub_scaled)[0]
                    proba = models[m_key].predict_proba(vec_sub_scaled)[0]
                    conf = np.max(proba)
                    
                    res_entry[f"{m_key}_prediction"] = pred_class
                    res_entry[f"{m_key}_confidence"] = round(float(conf), 4)
                    
        results.append(res_entry)
        
    df_res = pd.DataFrame(results)
    
    # Save Predictions CSV
    pred_csv_path = os.path.join(BASE_DIR, "outputs", "real_world_health_predictions.csv")
    df_res.to_csv(pred_csv_path, index=False)
    print(f"[OK] Saved real-world predictions to: {os.path.relpath(pred_csv_path, BASE_DIR)}")
    
    # --- 1. STAGE 1 GATING EVALUATION ---
    hibiscus_mask = df_res['true_species'] != 'non_hibiscus'
    non_hibiscus_mask = df_res['true_species'] == 'non_hibiscus'
    
    hibiscus_total = int(np.sum(hibiscus_mask))
    hibiscus_accepted = int(np.sum(df_res.loc[hibiscus_mask, 'stage1_prediction'] == 'hibiscus'))
    hibiscus_rejected = int(np.sum(df_res.loc[hibiscus_mask, 'stage1_prediction'] == 'non_hibiscus'))
    
    non_hibiscus_total = int(np.sum(non_hibiscus_mask))
    non_hibiscus_rejected = int(np.sum(df_res.loc[non_hibiscus_mask, 'stage1_prediction'] == 'non_hibiscus'))
    non_hibiscus_accepted = int(np.sum(df_res.loc[non_hibiscus_mask, 'stage1_prediction'] == 'hibiscus'))
    
    hibiscus_acc_rate = (hibiscus_accepted / hibiscus_total) * 100.0 if hibiscus_total > 0 else 0.0
    non_hibiscus_rej_rate = (non_hibiscus_rejected / non_hibiscus_total) * 100.0 if non_hibiscus_total > 0 else 0.0
    
    print("\n==================================================")
    print("STAGE 1 GATING PERFORMANCE ON REAL-WORLD TEST SET")
    print("==================================================")
    print(f"Hibiscus Samples Total     : {hibiscus_total}")
    print(f"  Accepted by Stage 1      : {hibiscus_accepted} ({hibiscus_acc_rate:.1f}%)")
    print(f"  False Rejections         : {hibiscus_rejected}")
    print(f"Non-Hibiscus Samples Total : {non_hibiscus_total}")
    print(f"  Correctly Rejected       : {non_hibiscus_rejected} ({non_hibiscus_rej_rate:.1f}%)")
    print(f"  False Acceptances        : {non_hibiscus_accepted}")
    
    # --- 2. END-TO-END EVALUATION FOR MODEL A, B, C ---
    eval_classes = ["healthy", "pale", "dried", "non_hibiscus"]
    y_true = df_res['ground_truth'].values
    
    comp_rows = []
    
    # Load normal test evaluation results for comparison CSV
    normal_comp_path = os.path.join(BASE_DIR, "outputs", "final_feature_model_test_comparison.csv")
    if os.path.exists(normal_comp_path):
        df_norm = pd.read_csv(normal_comp_path)
        for _, r in df_norm.iterrows():
            comp_rows.append({
                "dataset": "Normal Test",
                "model": r['feature_configuration'].split()[0],
                "accuracy": r['test_accuracy'],
                "precision_macro": r['test_precision_macro'],
                "recall_macro": r['test_recall_macro'],
                "f1_macro": r['test_f1_macro']
            })
            
    for m_key, (cols, desc, cnt) in subsets.items():
        y_pred = df_res[f"{m_key}_prediction"].values
        
        acc = accuracy_score(y_true, y_pred)
        prec_m = precision_score(y_true, y_pred, average='macro', zero_division=0)
        rec_m = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        rep_txt = classification_report(y_true, y_pred, target_names=eval_classes, digits=4, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=eval_classes)
        
        print(f"\n--------------------------------------------------")
        print(f"REAL-WORLD EVALUATION: {m_key} ({desc})")
        print(f"--------------------------------------------------")
        print(f"Overall Accuracy : {acc:.4f} ({int(acc*len(y_true))}/{len(y_true)})")
        print(f"Macro Precision  : {prec_m:.4f}")
        print(f"Macro Recall     : {rec_m:.4f}")
        print(f"Macro F1-Score   : {f1_m:.4f}")
        print("\nClassification Report:")
        print(rep_txt)
        print("Confusion Matrix:")
        print(cm)
        
        comp_rows.append({
            "dataset": "Real World",
            "model": m_key,
            "accuracy": acc,
            "precision_macro": prec_m,
            "recall_macro": rec_m,
            "f1_macro": f1_m
        })
        
        if m_key == "Model_C":
            # Save Model C confusion matrix plot
            cm_plot_file = os.path.join(BASE_DIR, "outputs", "real_world_health_confusion_matrix.png")
            save_confusion_matrix_plot(cm, eval_classes, "Real-World Two-Stage Confusion Matrix (Model C)", cm_plot_file)
            print(f"\n[OK] Real-World Confusion Matrix plot saved to: {os.path.relpath(cm_plot_file, BASE_DIR)}")
            
    # Save Generalization Comparison CSV
    df_gen = pd.DataFrame(comp_rows)
    gen_csv_path = os.path.join(BASE_DIR, "outputs", "generalization_comparison.csv")
    df_gen.to_csv(gen_csv_path, index=False)
    print(f"[OK] Generalization comparison table saved to: {os.path.relpath(gen_csv_path, BASE_DIR)}")
    
    # --- 3. STAGE 2 PERFORMANCE ON ACCEPTED HIBISCUS LEAVES ---
    accepted_hibiscus_df = df_res[hibiscus_mask & (df_res['stage1_prediction'] == 'hibiscus')]
    print("\n==================================================")
    print("STAGE 2 ACCURACY ON ACCEPTED HIBISCUS LEAVES ONLY")
    print("==================================================")
    print(f"Total Accepted Hibiscus Leaves: {len(accepted_hibiscus_df)} / {hibiscus_total}")
    
    for m_key in ["Model_A", "Model_B", "Model_C"]:
        corr_h = int(np.sum((accepted_hibiscus_df['ground_truth'] == 'healthy') & (accepted_hibiscus_df[f"{m_key}_prediction"] == 'healthy')))
        tot_h  = int(np.sum(accepted_hibiscus_df['ground_truth'] == 'healthy'))
        
        corr_p = int(np.sum((accepted_hibiscus_df['ground_truth'] == 'pale') & (accepted_hibiscus_df[f"{m_key}_prediction"] == 'pale')))
        tot_p  = int(np.sum(accepted_hibiscus_df['ground_truth'] == 'pale'))
        
        corr_d = int(np.sum((accepted_hibiscus_df['ground_truth'] == 'dried') & (accepted_hibiscus_df[f"{m_key}_prediction"] == 'dried')))
        tot_d  = int(np.sum(accepted_hibiscus_df['ground_truth'] == 'dried'))
        
        tot_corr = corr_h + corr_p + corr_d
        stg2_acc = (tot_corr / len(accepted_hibiscus_df)) * 100.0 if len(accepted_hibiscus_df) > 0 else 0.0
        
        print(f"\n{m_key} Stage 2 Results on Accepted Leaves:")
        print(f"  Healthy: {corr_h}/{tot_h} correct")
        print(f"  Pale   : {corr_p}/{tot_p} correct")
        print(f"  Dried  : {corr_d}/{tot_d} correct")
        print(f"  Stage 2 Accuracy on Accepted Leaves: {stg2_acc:.2f}% ({tot_corr}/{len(accepted_hibiscus_df)})")

    # --- 4. DETAILED FAILURE ANALYSIS ---
    print("\n==================================================")
    print("ITEMIZED REAL-WORLD FAILURE ANALYSIS (Model C)")
    print("==================================================")
    failures = df_res[df_res['ground_truth'] != df_res['Model_C_prediction']]
    
    if len(failures) == 0:
        print("No failure cases found! Perfect prediction on real-world test set.")
    else:
        print(f"Total Failure Cases: {len(failures)} / {len(df_res)}")
        for idx, f_row in failures.iterrows():
            stg1_pred = f_row['stage1_prediction']
            gt = f_row['ground_truth']
            pred = f_row['Model_C_prediction']
            
            if gt != 'non_hibiscus' and stg1_pred == 'non_hibiscus':
                err_type = "Stage 1 False Rejection"
            elif gt == 'non_hibiscus' and stg1_pred == 'hibiscus':
                err_type = "Stage 1 False Acceptance"
            else:
                err_type = f"Stage 2 {gt}/{pred} Confusion"
                
            print(f"\nImage             : {f_row['image_path']}")
            print(f"  Ground Truth    : {gt}")
            print(f"  Stage 1 Result  : {stg1_pred} (Conf: {f_row['stage1_confidence']})")
            print(f"  Stage 2 Model C : {pred} (Conf: {f_row['Model_C_confidence']})")
            print(f"  Error Category  : [{err_type}]")

    print("\n==================================================")
    print("REAL-WORLD GENERALIZATION TEST EVALUATION COMPLETE")
    print("==================================================")

if __name__ == "__main__":
    main()
