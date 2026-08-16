import os
import sys
import glob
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
    print("STAGE 2 FINAL MODEL COMPARISON ON FROZEN TEST SET")
    print("==================================================")
    
    test_dir = os.path.join(BASE_DIR, "dataset", "test")
    classes = ["healthy", "pale", "dried"] # Human readable list order
    pytorch_idx_to_class = {0: "dried", 1: "healthy", 2: "pale"}
    
    # 1. Test Set Validation & Inspection
    test_paths = []
    true_labels = []
    
    for cls in classes:
        cls_dir = os.path.join(test_dir, cls)
        paths = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")) + 
                       glob.glob(os.path.join(cls_dir, "*.jpeg")) + 
                       glob.glob(os.path.join(cls_dir, "*.png")))
        for p in paths:
            test_paths.append(p)
            true_labels.append(cls)
            
    print(f"Test Set Inspection:")
    counts = {c: true_labels.count(c) for c in classes}
    print(f"  Healthy: {counts['healthy']} (Target: 5)")
    print(f"  Pale   : {counts['pale']} (Target: 5)")
    print(f"  Dried  : {counts['dried']} (Target: 5)")
    print(f"  Total  : {len(test_paths)} (Target: 15)")
    
    if len(test_paths) != 15 or counts['healthy'] != 5 or counts['pale'] != 5 or counts['dried'] != 5:
        print("[!] ERROR: Discrepancy in test set counts!")
        sys.exit(1)
        
    print("[OK] Test set verified: exactly 15 images (5 per class).")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mobilenet_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # --- EVALUATE MODEL 1: Original MobileNetV2 ---
    orig_model_path = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    if not os.path.exists(orig_model_path):
        print(f"[!] ERROR: Original MobileNetV2 missing at {orig_model_path}")
        sys.exit(1)
        
    orig_model = MobileNetV2HealthClassifier(num_classes=3).to(device)
    ckpt_orig = torch.load(orig_model_path, map_location=device)
    if isinstance(ckpt_orig, dict) and "model_state_dict" in ckpt_orig:
        orig_model.load_state_dict(ckpt_orig["model_state_dict"])
    else:
        orig_model.load_state_dict(ckpt_orig)
    orig_model.eval()
    
    preds_orig = []
    confs_orig = []
    
    with torch.no_grad():
        for p in test_paths:
            img = Image.open(p).convert('RGB')
            tensor = mobilenet_transforms(img).unsqueeze(0).to(device)
            out = orig_model(tensor)
            probs = torch.softmax(out, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            
            preds_orig.append(pytorch_idx_to_class[pred_idx])
            confs_orig.append(round(probs[pred_idx].item(), 4))
            
    # --- EVALUATE MODEL 2: Augmented MobileNetV2 ---
    aug_model_path = os.path.join(BASE_DIR, "model", "best_health_model_augmented.pth")
    if not os.path.exists(aug_model_path):
        print(f"[!] ERROR: Augmented MobileNetV2 missing at {aug_model_path}")
        sys.exit(1)
        
    aug_model = MobileNetV2HealthClassifier(num_classes=3).to(device)
    ckpt_aug = torch.load(aug_model_path, map_location=device)
    if isinstance(ckpt_aug, dict) and "model_state_dict" in ckpt_aug:
        aug_model.load_state_dict(ckpt_aug["model_state_dict"])
    else:
        aug_model.load_state_dict(ckpt_aug)
    aug_model.eval()
    
    preds_aug = []
    confs_aug = []
    
    with torch.no_grad():
        for p in test_paths:
            img = Image.open(p).convert('RGB')
            tensor = mobilenet_transforms(img).unsqueeze(0).to(device)
            out = aug_model(tensor)
            probs = torch.softmax(out, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            
            preds_aug.append(pytorch_idx_to_class[pred_idx])
            confs_aug.append(round(probs[pred_idx].item(), 4))
            
    # --- EVALUATE MODEL 3: Feature-Based ML Model ---
    feat_model_path = os.path.join(BASE_DIR, "model", "best_health_feature_model.pkl")
    scaler_path     = os.path.join(BASE_DIR, "model", "health_feature_scaler.pkl")
    names_path      = os.path.join(BASE_DIR, "model", "health_feature_names.json")
    
    if not os.path.exists(feat_model_path) or not os.path.exists(scaler_path) or not os.path.exists(names_path):
        print("[!] ERROR: Feature model artifacts missing!")
        sys.exit(1)
        
    feat_model = joblib.load(feat_model_path)
    scaler     = joblib.load(scaler_path)
    with open(names_path, "r") as f:
        used_cols = json.load(f)
        
    preds_feat = []
    confs_feat = []
    
    for p in test_paths:
        grouped_dict, vector, feat_names = extract_all_health_features(p)
        sub_indices = [feat_names.index(c) for c in used_cols]
        vec_sub = vector[sub_indices].reshape(1, -1)
        vec_sub_scaled = scaler.transform(vec_sub)
        
        pred_c = feat_model.predict(vec_sub_scaled)[0]
        if hasattr(feat_model, "predict_proba"):
            probs_c = feat_model.predict_proba(vec_sub_scaled)[0]
            conf_c = round(float(np.max(probs_c)), 4)
        else:
            conf_c = None
            
        preds_feat.append(pred_c)
        confs_feat.append(conf_c)
        
    # --- EVALUATION METRICS REPORTING ---
    eval_models = [
        ("Original MobileNetV2", "Baseline PyTorch", preds_orig, confs_orig, "test_original_mobilenet"),
        ("Augmented MobileNetV2", "Augmented PyTorch", preds_aug, confs_aug, "test_augmented_mobilenet"),
        ("Feature-Based ML", "Random Forest (Model A)", preds_feat, confs_feat, "test_feature_model")
    ]
    
    comp_rows = []
    out_dir = os.path.join(BASE_DIR, "outputs")
    
    for name, method, preds, confs, prefix in eval_models:
        acc = accuracy_score(true_labels, preds)
        prec_m = precision_score(true_labels, preds, average='macro', zero_division=0)
        rec_m = recall_score(true_labels, preds, average='macro', zero_division=0)
        f1_m = f1_score(true_labels, preds, average='macro', zero_division=0)
        
        rep_txt = classification_report(true_labels, preds, target_names=classes, digits=4, zero_division=0)
        cm = confusion_matrix(true_labels, preds, labels=classes)
        
        print(f"\n--------------------------------------------------")
        print(f"EVALUATION: {name}")
        print(f"--------------------------------------------------")
        print(f"Test Accuracy    : {acc:.4f} ({int(acc*len(true_labels))}/{len(true_labels)})")
        print(f"Macro Precision  : {prec_m:.4f}")
        print(f"Macro Recall     : {rec_m:.4f}")
        print(f"Macro F1-Score   : {f1_m:.4f}")
        print("\nClassification Report:")
        print(rep_txt)
        print("Confusion Matrix:")
        print(cm)
        
        # Save Report TXT & CM Plot
        rpt_file = os.path.join(out_dir, f"{prefix}_report.txt")
        with open(rpt_file, "w") as f:
            f.write(f"EVALUATION REPORT FOR {name}\n")
            f.write(f"Test Accuracy: {acc:.4f}\n")
            f.write(f"Macro Precision: {prec_m:.4f}\n")
            f.write(f"Macro Recall: {rec_m:.4f}\n")
            f.write(f"Macro F1: {f1_m:.4f}\n\n")
            f.write(rep_txt)
            f.write("\nConfusion Matrix:\n")
            f.write(np.array2string(cm))
            
        cm_file = os.path.join(out_dir, f"{prefix}_confusion_matrix.png")
        save_cm_plot(cm, classes, f"Test Set Confusion Matrix ({name})", cm_file)
        
        comp_rows.append({
            "model": name,
            "training_method": method,
            "test_accuracy": acc,
            "precision_macro": prec_m,
            "recall_macro": rec_m,
            "f1_macro": f1_m
        })
        
    # Save Comparison CSV
    df_comp = pd.DataFrame(comp_rows)
    comp_csv = os.path.join(out_dir, "final_stage2_model_comparison.csv")
    df_comp.to_csv(comp_csv, index=False)
    print(f"\n[OK] Saved final Stage 2 model comparison table to: {os.path.relpath(comp_csv, BASE_DIR)}")
    
    # Save Itemized Predictions CSV
    df_preds = pd.DataFrame({
        "image_path": [os.path.relpath(p, BASE_DIR) for p in test_paths],
        "true_class": true_labels,
        "original_mobilenet_prediction": preds_orig,
        "original_mobilenet_confidence": confs_orig,
        "augmented_mobilenet_prediction": preds_aug,
        "augmented_mobilenet_confidence": confs_aug,
        "feature_model_prediction": preds_feat,
        "feature_model_confidence": confs_feat
    })
    
    preds_csv = os.path.join(out_dir, "final_stage2_test_predictions.csv")
    df_preds.to_csv(preds_csv, index=False)
    print(f"[OK] Saved itemized Stage 2 test predictions to: {os.path.relpath(preds_csv, BASE_DIR)}")
    
    # Model Disagreements & Errors Comparison
    print("\n==================================================")
    print("MODEL DISAGREEMENTS & ERROR ANALYSIS")
    print("==================================================")
    disagreements = []
    for idx, row in df_preds.iterrows():
        t = row['true_class']
        po = row['original_mobilenet_prediction']
        pa = row['augmented_mobilenet_prediction']
        pf = row['feature_model_prediction']
        
        if not (po == pa == pf == t):
            disagreements.append(row)
            
    if len(disagreements) == 0:
        print("All 3 models AGREE on 100% of the 15 test set images! Zero model disagreements found.")
    else:
        print(f"Found {len(disagreements)} disagreement cases:")
        for d in disagreements:
            print(f"\nImage: {d['image_path']}")
            print(f"  True Class          : {d['true_class']}")
            print(f"  Original MobileNetV2: {d['original_mobilenet_prediction']} (Conf: {d['original_mobilenet_confidence']})")
            print(f"  Augmented MobileNetV2: {d['augmented_mobilenet_prediction']} (Conf: {d['augmented_mobilenet_confidence']})")
            print(f"  Feature-Based ML   : {d['feature_model_prediction']} (Conf: {d['feature_model_confidence']})")

    print("\n==================================================")
    print("STAGE 2 FINAL MODEL COMPARISON COMPLETE")
    print("==================================================")

if __name__ == "__main__":
    main()
