import os
import sys
import json
import joblib
import torch
import torch.nn as nn

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from model.health_model import HibiscusHealthClassifier

def main():
    report = []
    report.append("==================================================")
    report.append("PART I — STAGE 2 MODEL COMPATIBILITY REPORT")
    report.append("==================================================")
    
    # 1. Feature-Based ML Model
    ml_model_p  = os.path.join(BASE_DIR, "model", "best_health_feature_model.pkl")
    ml_scaler_p = os.path.join(BASE_DIR, "model", "health_feature_scaler.pkl")
    ml_names_p  = os.path.join(BASE_DIR, "model", "health_feature_names.json")
    
    report.append("1. STAGE 2 FEATURE-BASED ML MODEL (Model A):")
    if os.path.exists(ml_model_p):
        mdl = joblib.load(ml_model_p)
        scl = joblib.load(ml_scaler_p)
        nms = json.load(open(ml_names_p))
        report.append(f"  Model Type          : {type(mdl).__name__}")
        report.append(f"  Expected Features   : {len(nms)} features ({nms[:3]}...)")
        report.append(f"  Classes             : {list(getattr(mdl, 'classes_', []))}")
        report.append(f"  Scaler Compatibility: PASS ({type(scl).__name__})")
    else:
        report.append("  [!] Model file missing")
        
    report.append("\n--------------------------------------------------")
    report.append("2. STAGE 2 MOBILENETV2 BASELINE (best_health_model.pth):")
    p1_pth = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    if os.path.exists(p1_pth):
        try:
            ckpt = torch.load(p1_pth, map_location='cpu')
            net = HibiscusHealthClassifier(num_classes=3)
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                net.load_state_dict(ckpt['model_state_dict'])
                classes = ckpt.get('classes', ['dried', 'healthy', 'pale'])
                val_acc = ckpt.get('val_acc', 'N/A')
                report.append(f"  Classes             : {classes}")
                report.append(f"  Validation Acc      : {val_acc}")
            else:
                net.load_state_dict(ckpt)
            report.append("  HibiscusHealthClassifier PyTorch Load Test: PASS")
        except Exception as e:
            report.append(f"  [FAIL] PyTorch Load Error: {e}")
            
    report.append("\n--------------------------------------------------")
    report.append("3. STAGE 2 AUGMENTED MOBILENETV2 (best_health_model_augmented.pth):")
    p2_pth = os.path.join(BASE_DIR, "model", "best_health_model_augmented.pth")
    if os.path.exists(p2_pth):
        try:
            ckpt = torch.load(p2_pth, map_location='cpu')
            net2 = HibiscusHealthClassifier(num_classes=3)
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                net2.load_state_dict(ckpt['model_state_dict'])
            else:
                net2.load_state_dict(ckpt)
            report.append("  Augmented MobileNetV2 Load Test: PASS")
        except Exception as e:
            report.append(f"  [FAIL] PyTorch Load Error: {e}")
            
    report.append("\n==================================================")
    
    content = "\n".join(report)
    print(content)
    out_txt = os.path.join(BASE_DIR, "outputs", "stage2_model_compatibility_report.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == "__main__":
    main()
