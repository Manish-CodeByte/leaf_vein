import os
import sys
import json
import joblib
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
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

from Identification.identify import identify_species
from Identification.Features.health_feature_extractor import extract_all_health_features

class MobileNetV2HealthClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(MobileNetV2HealthClassifier, self).__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT
        self.backbone = models.mobilenet_v2(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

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
    print("STAGE 2 FINAL INDEPENDENT REAL-WORLD MODEL COMPARISON")
    print("==================================================")
    
    gt_csv_path = os.path.join(BASE_DIR, "dataset", "real_world_ground_truth.csv")
    if not os.path.exists(gt_csv_path):
        print(f"[!] ERROR: Ground truth CSV missing at {gt_csv_path}")
        sys.exit(1)
        
    df_gt = pd.read_csv(gt_csv_path)
    print(f"Real-World Dataset Size: {len(df_gt)} images")
    
    df_gt['ground_truth'] = df_gt.apply(
        lambda r: 'non_hibiscus' if str(r['true_species']).strip().lower() == 'non_hibiscus' else str(r['true_health']).strip().lower(),
        axis=1
    )
    
    class_dist = df_gt['ground_truth'].value_counts().to_dict()
    print("Class Distribution:")
    for k, v in class_dist.items():
        print(f"  {k}: {v}")
        
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mobilenet_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    pytorch_idx_to_class = {0: "dried", 1: "healthy", 2: "pale"}
    
    # 1. Load Model A: Original MobileNetV2
    orig_model_path = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    orig_model = MobileNetV2HealthClassifier(num_classes=3).to(device)
    ckpt_orig = torch.load(orig_model_path, map_location=device)
    if isinstance(ckpt_orig, dict) and "model_state_dict" in ckpt_orig:
        orig_model.load_state_dict(ckpt_orig["model_state_dict"])
    else:
        orig_model.load_state_dict(ckpt_orig)
    orig_model.eval()
    
    # 2. Load Model B: Augmented MobileNetV2
    aug_model_path = os.path.join(BASE_DIR, "model", "best_health_model_augmented.pth")
    aug_model = MobileNetV2HealthClassifier(num_classes=3).to(device)
    ckpt_aug = torch.load(aug_model_path, map_location=device)
    if isinstance(ckpt_aug, dict) and "model_state_dict" in ckpt_aug:
        aug_model.load_state_dict(ckpt_aug["model_state_dict"])
    else:
        aug_model.load_state_dict(ckpt_aug)
    aug_model.eval()
    
    # 3. Load Model C: Feature-Based ML Model
    feat_model_path = os.path.join(BASE_DIR, "model", "best_health_feature_model.pkl")
    scaler_path     = os.path.join(BASE_DIR, "model", "health_feature_scaler.pkl")
    names_path      = os.path.join(BASE_DIR, "model", "health_feature_names.json")
    
    feat_model = joblib.load(feat_model_path)
    scaler     = joblib.load(scaler_path)
    with open(names_path, "r") as f:
        used_cols = json.load(f)
        
    # Execute BLIND TWO-STAGE INFERENCE
    results = []
    
    print("\n--------------------------------------------------")
    print("RUNNING BLIND TWO-STAGE INFERENCE FOR ALL MODELS")
    print("--------------------------------------------------")
    
    for idx, row in df_gt.iterrows():
        img_rel_path = row['image_path']
        img_full_path = os.path.join(BASE_DIR, img_rel_path)
        gt_label = row['ground_truth']
        true_species = row['true_species']
        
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
            for prefix in ["original_mobilenet", "augmented_mobilenet", "feature_model"]:
                res_entry[f"{prefix}_prediction"] = "non_hibiscus"
                res_entry[f"{prefix}_confidence"] = None
        else:
            # Stage 1 ACCEPTED -> Run Stage 2 Models
            pil_img = Image.open(img_full_path).convert('RGB')
            tensor = mobilenet_transforms(pil_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                # Model A (Original MobileNetV2)
                out_orig = orig_model(tensor)
                probs_orig = torch.softmax(out_orig, dim=1)[0]
                idx_orig = torch.argmax(probs_orig).item()
                res_entry["original_mobilenet_prediction"] = pytorch_idx_to_class[idx_orig]
                res_entry["original_mobilenet_confidence"] = round(probs_orig[idx_orig].item(), 4)
                
                # Model B (Augmented MobileNetV2)
                out_aug = aug_model(tensor)
                probs_aug = torch.softmax(out_aug, dim=1)[0]
                idx_aug = torch.argmax(probs_aug).item()
                res_entry["augmented_mobilenet_prediction"] = pytorch_idx_to_class[idx_aug]
                res_entry["augmented_mobilenet_confidence"] = round(probs_aug[idx_aug].item(), 4)
                
            # Model C (Feature-Based ML Model)
            grouped_dict, vector, feat_names = extract_all_health_features(img_full_path)
            if vector is not None:
                sub_indices = [feat_names.index(c) for c in used_cols]
                vec_sub = vector[sub_indices].reshape(1, -1)
                vec_sub_scaled = scaler.transform(vec_sub)
                
                pred_c = feat_model.predict(vec_sub_scaled)[0]
                if hasattr(feat_model, "predict_proba"):
                    probs_c = feat_model.predict_proba(vec_sub_scaled)[0]
                    conf_c = round(float(np.max(probs_c)), 4)
                else:
                    conf_c = None
                    
                res_entry["feature_model_prediction"] = pred_c
                res_entry["feature_model_confidence"] = conf_c
            else:
                res_entry["feature_model_prediction"] = "non_hibiscus"
                res_entry["feature_model_confidence"] = None
                
        results.append(res_entry)
        
    df_res = pd.DataFrame(results)
    
    # Save Predictions CSV
    preds_csv = os.path.join(BASE_DIR, "outputs", "final_real_world_model_predictions.csv")
    df_res.to_csv(preds_csv, index=False)
    print(f"\n[OK] Saved itemized real-world predictions to: {os.path.relpath(preds_csv, BASE_DIR)}")
    
    # --- STAGE 1 GATING PERFORMANCE ---
    hibiscus_mask = df_res['true_species'] != 'non_hibiscus'
    non_hibiscus_mask = df_res['true_species'] == 'non_hibiscus'
    
    hibiscus_total = int(np.sum(hibiscus_mask))
    hibiscus_accepted = int(np.sum(df_res.loc[hibiscus_mask, 'stage1_prediction'] == 'hibiscus'))
    hibiscus_rejected = int(np.sum(df_res.loc[hibiscus_mask, 'stage1_prediction'] == 'non_hibiscus'))
    
    non_hibiscus_total = int(np.sum(non_hibiscus_mask))
    non_hibiscus_rejected = int(np.sum(df_res.loc[non_hibiscus_mask, 'stage1_prediction'] == 'non_hibiscus'))
    non_hibiscus_accepted = int(np.sum(df_res.loc[non_hibiscus_mask, 'stage1_prediction'] == 'hibiscus'))
    
    hibiscus_recall = (hibiscus_accepted / hibiscus_total) * 100.0 if hibiscus_total > 0 else 0.0
    non_hibiscus_spec = (non_hibiscus_rejected / non_hibiscus_total) * 100.0 if non_hibiscus_total > 0 else 0.0
    
    print("\n==================================================")
    print("STAGE 1 GATING PERFORMANCE SUMMARY")
    print("==================================================")
    print(f"Hibiscus Samples Total     : {hibiscus_total}")
    print(f"  Accepted by Stage 1      : {hibiscus_accepted} ({hibiscus_recall:.1f}% recall)")
    print(f"  False Rejections         : {hibiscus_rejected}")
    print(f"Non-Hibiscus Samples Total : {non_hibiscus_total}")
    print(f"  Correctly Rejected       : {non_hibiscus_rejected} ({non_hibiscus_spec:.1f}% specificity)")
    print(f"  False Acceptances        : {non_hibiscus_accepted}")
    
    # --- EVALUATIONS & COMPARISONS ---
    eval_models = [
        ("Original MobileNetV2", "original_mobilenet", "final_real_world_original_mobilenet_cm.png"),
        ("Augmented MobileNetV2", "augmented_mobilenet", "final_real_world_augmented_mobilenet_cm.png"),
        ("Feature-Based ML", "feature_model", "final_real_world_feature_model_cm.png")
    ]
    
    accepted_hibiscus_df = df_res[hibiscus_mask & (df_res['stage1_prediction'] == 'hibiscus')]
    y_true_accepted = accepted_hibiscus_df['ground_truth'].values
    health_classes = ["healthy", "pale", "dried"]
    
    e2e_classes = ["healthy", "pale", "dried", "non_hibiscus"]
    y_true_e2e = df_res['ground_truth'].values
    
    comp_rows = []
    out_dir = os.path.join(BASE_DIR, "outputs")
    
    for name, prefix, cm_filename in eval_models:
        # Stage 2 metrics on accepted leaves only
        y_pred_stg2 = accepted_hibiscus_df[f"{prefix}_prediction"].values
        stg2_acc = accuracy_score(y_true_accepted, y_pred_stg2)
        stg2_prec = precision_score(y_true_accepted, y_pred_stg2, average='macro', zero_division=0)
        stg2_rec  = recall_score(y_true_accepted, y_pred_stg2, average='macro', zero_division=0)
        stg2_f1   = f1_score(y_true_accepted, y_pred_stg2, average='macro', zero_division=0)
        
        # End-to-end pipeline metrics
        y_pred_e2e = df_res[f"{prefix}_prediction"].values
        e2e_acc  = accuracy_score(y_true_e2e, y_pred_e2e)
        e2e_prec = precision_score(y_true_e2e, y_pred_e2e, average='macro', zero_division=0)
        e2e_rec  = recall_score(y_true_e2e, y_pred_e2e, average='macro', zero_division=0)
        e2e_f1   = f1_score(y_true_e2e, y_pred_e2e, average='macro', zero_division=0)
        
        cm_e2e = confusion_matrix(y_true_e2e, y_pred_e2e, labels=e2e_classes)
        
        print(f"\n--------------------------------------------------")
        print(f"EVALUATION: {name}")
        print(f"--------------------------------------------------")
        print(f"Stage 2 Accuracy on Accepted Leaves ({len(accepted_hibiscus_df)} leaves): {stg2_acc*100:.2f}% ({int(stg2_acc*len(y_true_accepted))}/{len(y_true_accepted)})")
        print(f"  Stage 2 Macro Precision : {stg2_prec:.4f}")
        print(f"  Stage 2 Macro Recall    : {stg2_rec:.4f}")
        print(f"  Stage 2 Macro F1-Score  : {stg2_f1:.4f}")
        print(f"\nEnd-to-End Two-Stage Pipeline Accuracy: {e2e_acc*100:.2f}% ({int(e2e_acc*len(y_true_e2e))}/{len(y_true_e2e)})")
        print(f"  End-to-End Macro Precision : {e2e_prec:.4f}")
        print(f"  End-to-End Macro Recall    : {e2e_rec:.4f}")
        print(f"  End-to-End Macro F1-Score  : {e2e_f1:.4f}")
        print("\nEnd-to-End Confusion Matrix:")
        print(cm_e2e)
        
        cm_plot_file = os.path.join(out_dir, cm_filename)
        save_cm_plot(cm_e2e, e2e_classes, f"Real-World Confusion Matrix ({name})", cm_plot_file)
        
        comp_rows.append({
            "model": name,
            "stage2_accepted_hibiscus_accuracy": round(stg2_acc, 4),
            "stage2_macro_precision": round(stg2_prec, 4),
            "stage2_macro_recall": round(stg2_rec, 4),
            "stage2_macro_f1": round(stg2_f1, 4),
            "end_to_end_accuracy": round(e2e_acc, 4),
            "end_to_end_macro_precision": round(e2e_prec, 4),
            "end_to_end_macro_recall": round(e2e_rec, 4),
            "end_to_end_macro_f1": round(e2e_f1, 4)
        })
        
    df_comp = pd.DataFrame(comp_rows)
    comp_csv_path = os.path.join(out_dir, "final_real_world_model_comparison.csv")
    df_comp.to_csv(comp_csv_path, index=False)
    print(f"\n[OK] Saved final real-world comparison table to: {os.path.relpath(comp_csv_path, BASE_DIR)}")
    
    # --- FAILURE ANALYSIS & ERROR CATEGORIZATION ---
    print("\n==================================================")
    print("ITEMIZED REAL-WORLD FAILURE ANALYSIS")
    print("==================================================")
    
    for idx, row in df_res.iterrows():
        gt = row['ground_truth']
        s1_pred = row['stage1_prediction']
        po = row['original_mobilenet_prediction']
        pa = row['augmented_mobilenet_prediction']
        pf = row['feature_model_prediction']
        
        is_error_orig = po != gt
        is_error_aug  = pa != gt
        is_error_feat = pf != gt
        
        if is_error_orig or is_error_aug or is_error_feat:
            print(f"\nImage: {row['image_path']}")
            print(f"  Ground Truth          : {gt}")
            print(f"  Stage 1 Result        : {s1_pred} (Conf: {row['stage1_confidence']})")
            print(f"  Original MobileNetV2  : {po} (Conf: {row['original_mobilenet_confidence']})")
            print(f"  Augmented MobileNetV2 : {pa} (Conf: {row['augmented_mobilenet_confidence']})")
            print(f"  Feature-Based ML Model: {pf} (Conf: {row['feature_model_confidence']})")
            
            # Categorize error type
            if gt != 'non_hibiscus' and s1_pred == 'non_hibiscus':
                cat = "A. Stage 1 False Rejection"
            elif gt == 'non_hibiscus' and s1_pred == 'hibiscus':
                cat = "B. Stage 1 False Acceptance"
            elif is_error_orig and not is_error_aug and not is_error_feat:
                cat = "C. Original MobileNetV2 error"
            elif is_error_aug and not is_error_orig and not is_error_feat:
                cat = "D. Augmented MobileNetV2 error"
            elif is_error_feat and not is_error_orig and not is_error_aug:
                cat = "E. Feature-model error"
            else:
                cat = "Mixed / Stage 2 error"
                
            print(f"  Error Category        : [{cat}]")

    print("\n==================================================")
    print("FINAL INDEPENDENT REAL-WORLD EVALUATION COMPLETE")
    print("==================================================")

if __name__ == "__main__":
    main()
