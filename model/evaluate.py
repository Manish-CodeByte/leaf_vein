import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from model.health_model import get_model, CLASSES, CLASS_TO_IDX, IDX_TO_CLASS

def evaluate_test_set():
    print("==================================================")
    print("EVALUATING STAGE 2 HEALTH CLASSIFIER ON TEST SET")
    print("==================================================")
    
    test_dir = os.path.join(BASE_DIR, "dataset", "test")
    checkpoint_path = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    outputs_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    if not os.path.exists(checkpoint_path):
        print(f"[!] ERROR: Trained model checkpoint not found at: {checkpoint_path}")
        sys.exit(1)

    if not os.path.exists(test_dir):
        print(f"[!] ERROR: Test dataset directory not found at: {test_dir}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model architecture and best weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_model(num_classes=len(CLASSES), freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Deterministic test transform
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_predictions = []
    y_true = []
    y_pred = []

    print("\nProcessing TEST images...")
    
    for cls in CLASSES:
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.exists(cls_dir):
            continue
            
        filenames = sorted(os.listdir(cls_dir))
        for fname in filenames:
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
                
            img_path = os.path.join(cls_dir, fname)
            rel_path = os.path.relpath(img_path, BASE_DIR)
            
            try:
                pil_img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"[!] Error reading image {img_path}: {e}")
                continue

            tensor_img = test_transform(pil_img).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(tensor_img)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]

            pred_idx = np.argmax(probs)
            pred_class = IDX_TO_CLASS[pred_idx]
            conf = float(probs[pred_idx])

            # Class probabilities dictionary matching index order
            # Index order in CLASSES: ["healthy", "pale", "dried"] or as defined in CLASS_TO_IDX
            healthy_prob = float(probs[CLASS_TO_IDX["healthy"]])
            pale_prob = float(probs[CLASS_TO_IDX["pale"]])
            dried_prob = float(probs[CLASS_TO_IDX["dried"]])

            is_correct = (pred_class == cls)

            y_true.append(CLASS_TO_IDX[cls])
            y_pred.append(pred_idx)

            test_predictions.append({
                "image_path": rel_path,
                "true_class": cls,
                "predicted_class": pred_class,
                "healthy_probability": healthy_prob,
                "pale_probability": pale_prob,
                "dried_probability": dried_prob,
                "confidence": conf,
                "correct": is_correct
            })

    if len(test_predictions) == 0:
        print("[!] ERROR: No test samples found or evaluated.")
        sys.exit(1)

    # Save to outputs/test_predictions.csv
    df_preds = pd.DataFrame(test_predictions)
    csv_path = os.path.join(outputs_dir, "test_predictions.csv")
    df_preds.to_csv(csv_path, index=False)
    print(f"\n[OK] Saved all test predictions to: {csv_path}")

    # Compute Actual Metrics
    acc = np.mean(df_preds["correct"])
    print(f"\n==================================================")
    print(f"TEST ACCURACY: {acc * 100:.2f}% ({sum(df_preds['correct'])}/{len(df_preds)} correct)")
    print(f"==================================================")

    # Generate Scikit-Learn Classification Report
    target_names = [IDX_TO_CLASS[i] for i in range(len(CLASSES))]
    clf_report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print("\nClassification Report:")
    print(clf_report)

    # Save report to outputs/classification_report.txt
    report_path = os.path.join(outputs_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"TEST ACCURACY: {acc * 100:.2f}%\n\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write(clf_report)
    print(f"Saved classification report to: {report_path}")

    # Generate Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    # Save confusion matrix plot to outputs/confusion_matrix.png
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names,
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
    plt.ylabel("True Label", fontsize=12, fontweight="bold")
    plt.title(f"Stage 2 Health Classifier Confusion Matrix\n(Test Accuracy: {acc * 100:.2f}%)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    
    cm_path = os.path.join(outputs_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to: {cm_path}")

if __name__ == "__main__":
    evaluate_test_set()
