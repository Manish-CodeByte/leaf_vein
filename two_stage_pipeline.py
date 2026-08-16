import os
import sys
import argparse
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

def run_two_stage_pipeline(image_path, ground_truth_species=None, ground_truth_health=None):
    """
    Executes the two-stage Hibiscus leaf analysis pipeline:
    STAGE 1: Species Identification (Hibiscus vs Non-Hibiscus gate)
    STAGE 2: Health Status Classification (Healthy vs Pale vs Dried) - ONLY executed if Stage 1 ACCEPTS.
    """
    print("==================================================")
    print("TWO-STAGE HIBISCUS LEAF IDENTIFICATION & HEALTH PIPELINE")
    print("==================================================")
    print(f"Input Image: {os.path.basename(image_path)}")
    print(f"Image Path: {image_path}\n")

    if not os.path.exists(image_path):
        print(f"[!] ERROR: Input image not found at: {image_path}")
        return None

    # ---------------------------------------------------------
    # STAGE 1: SPECIES IDENTIFICATION GATE
    # ---------------------------------------------------------
    print("--------------------------------------------------")
    print("STAGE 1: HIBISCUS SPECIES IDENTIFIER")
    print("--------------------------------------------------")
    is_hibiscus, stage1_conf, stage1_msg = identify_species(image_path)

    print(f"\nSpecies Gate Result: {'ACCEPTED' if is_hibiscus else 'REJECTED'}")
    print(f"Identifier Confidence: {stage1_conf:.2f}")
    print(f"Details: {stage1_msg}")

    if not is_hibiscus:
        print("\n--------------------------------------------------")
        print("PIPELINE HALTED AT STAGE 1")
        print("--------------------------------------------------")
        print("Reason: Image was rejected by Stage 1 species gate.")
        print("Stage 2 Health Classifier: BYPASSED / NOT EXECUTED")
        print("\nFINAL RESULT:")
        print("  Not a Rosa-sinensis (Hibiscus) leaf")
        print("==================================================\n")
        return {
            "stage1_passed": False,
            "stage1_confidence": stage1_conf,
            "stage2_result": None,
            "final_verdict": "Not a Rosa-sinensis leaf"
        }

    # ---------------------------------------------------------
    # STAGE 2: HEALTH CLASSIFIER (Only reached if Stage 1 passed)
    # ---------------------------------------------------------
    print("\n--------------------------------------------------")
    print("STAGE 2: HIBISCUS LEAF HEALTH CLASSIFIER")
    print("--------------------------------------------------")
    
    checkpoint_path = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    if not os.path.exists(checkpoint_path):
        print(f"[!] ERROR: Stage 2 model checkpoint missing: {checkpoint_path}")
        return None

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

    pil_img = Image.open(image_path).convert("RGB")
    tensor_img = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(torch.argmax(logits, dim=1).item())
    health_class = IDX_TO_CLASS[pred_idx]
    stage2_conf = float(probs[pred_idx])

    prob_dict = {IDX_TO_CLASS[i]: float(probs[i]) for i in range(len(CLASSES))}

    print("Model Probabilities:")
    for cls_name in ["healthy", "pale", "dried"]:
        print(f"  {cls_name.capitalize():<8}: {prob_dict.get(cls_name, 0.0):.4f} ({prob_dict.get(cls_name, 0.0)*100:.1f}%)")

    print(f"\nStage 2 Health Prediction: {health_class.upper()}")
    print(f"Stage 2 Confidence: {stage2_conf * 100:.1f}%")

    final_verdict = f"Hibiscus leaf — {health_class.upper()}"

    print("\n--------------------------------------------------")
    print("FINAL TWO-STAGE PIPELINE VERDICT")
    print("--------------------------------------------------")
    print(f"Stage 1 Species Gate : ACCEPTED (Confidence: {stage1_conf:.2f})")
    print(f"Stage 2 Health Class : {health_class.upper()} (Confidence: {stage2_conf*100:.1f}%)")
    print(f"\nFINAL RESULT:")
    print(f"  {final_verdict}")
    print("==================================================\n")

    return {
        "stage1_passed": True,
        "stage1_confidence": stage1_conf,
        "stage2_class": health_class,
        "stage2_confidence": stage2_conf,
        "stage2_probabilities": prob_dict,
        "final_verdict": final_verdict
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End Two-Stage Hibiscus Identification and Health Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Path to input leaf image")
    
    args = parser.parse_args()
    run_two_stage_pipeline(args.image)
