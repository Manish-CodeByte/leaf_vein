import os
import sys
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

from Identification.identify import identify_species
from model.health_model import get_model, CLASSES, CLASS_TO_IDX, IDX_TO_CLASS

def run_real_world_predictions():
    print("==================================================")
    print("RUNNING BLIND REAL-WORLD INFERENCE (NO GROUND TRUTH)")
    print("==================================================")
    
    test_dir = os.path.join(BASE_DIR, "dataset", "real_world_test")
    outputs_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    if not os.path.exists(test_dir):
        print(f"[!] ERROR: Directory missing: {test_dir}")
        sys.exit(1)

    # Load Stage 2 Model Checkpoint
    checkpoint_path = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    if not os.path.exists(checkpoint_path):
        print(f"[!] ERROR: Stage 2 model checkpoint missing: {checkpoint_path}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_model(num_classes=len(CLASSES), freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    filenames = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    predictions = []

    print(f"Executing blind inference on {len(filenames)} real-world images...\n")

    for fname in filenames:
        img_path = os.path.join(test_dir, fname)
        rel_path = f"dataset/real_world_test/{fname}"

        # ---------------------------------------------------------
        # STAGE 1: SPECIES IDENTIFIER GATE
        # ---------------------------------------------------------
        is_hibiscus, stage1_conf, stage1_msg = identify_species(img_path)
        id_prediction = "Hibiscus" if is_hibiscus else "Non-Hibiscus"

        if not is_hibiscus:
            # Stage 2 BYPASSED if rejected
            predictions.append({
                "image_path": rel_path,
                "identifier_prediction": id_prediction,
                "identifier_confidence": stage1_conf,
                "health_prediction": "N/A (Rejected at Stage 1)",
                "healthy_probability": 0.0,
                "pale_probability": 0.0,
                "dried_probability": 0.0,
                "health_confidence": 0.0
            })
            print(f"[{fname}] Stage 1: REJECTED ({stage1_conf:.2f}) -> Stage 2: BYPASSED")
            continue

        # ---------------------------------------------------------
        # STAGE 2: HEALTH CLASSIFIER (Only executed if Stage 1 passed)
        # ---------------------------------------------------------
        try:
            pil_img = Image.open(img_path).convert("RGB")
            tensor_img = preprocess(pil_img).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(tensor_img)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]

            pred_idx = int(torch.argmax(logits, dim=1).item())
            health_class = IDX_TO_CLASS[pred_idx]
            health_conf = float(probs[pred_idx])

            prob_healthy = float(probs[CLASS_TO_IDX["healthy"]])
            prob_pale = float(probs[CLASS_TO_IDX["pale"]])
            prob_dried = float(probs[CLASS_TO_IDX["dried"]])

            predictions.append({
                "image_path": rel_path,
                "identifier_prediction": id_prediction,
                "identifier_confidence": stage1_conf,
                "health_prediction": health_class,
                "healthy_probability": prob_healthy,
                "pale_probability": prob_pale,
                "dried_probability": prob_dried,
                "health_confidence": health_conf
            })
            print(f"[{fname}] Stage 1: ACCEPTED ({stage1_conf:.2f}) -> Stage 2: {health_class.upper()} ({health_conf*100:.1f}%)")
        except Exception as e:
            print(f"[!] Error processing {fname} in Stage 2: {e}")

    # Save outputs/real_world_predictions.csv
    df_preds = pd.DataFrame(predictions)
    output_csv = os.path.join(outputs_dir, "real_world_predictions.csv")
    df_preds.to_csv(output_csv, index=False)
    print(f"\n[OK] Blind real-world predictions saved to: {output_csv}")

if __name__ == "__main__":
    run_real_world_predictions()
