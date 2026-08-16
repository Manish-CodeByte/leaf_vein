import os
import sys
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from model.health_model import get_model, CLASSES, CLASS_TO_IDX, IDX_TO_CLASS

def predict_single_image(image_path, ground_truth=None):
    """
    Runs single-image inference for Stage 2 Health Classifier.
    """
    if not os.path.exists(image_path):
        print(f"[!] ERROR: Image file not found at: {image_path}")
        return None

    checkpoint_path = os.path.join(BASE_DIR, "model", "best_health_model.pth")
    if not os.path.exists(checkpoint_path):
        print(f"[!] ERROR: Trained model checkpoint not found at: {checkpoint_path}")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model architecture and trained weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_model(num_classes=len(CLASSES), freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Preprocessing matching validation / test pipeline
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        pil_img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"[!] ERROR: Failed to open image: {e}")
        return None

    tensor_img = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(torch.argmax(logits, dim=1).item())
    pred_class = IDX_TO_CLASS[pred_idx]
    confidence = float(probs[pred_idx])

    # Probability dictionary
    prob_dict = {IDX_TO_CLASS[i]: float(probs[i]) for i in range(len(CLASSES))}

    print("\n--------------------------------------------------")
    print(f"STAGE 2 HEALTH CLASSIFICATION REPORT")
    print("--------------------------------------------------")
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Image Path: {image_path}")
    print("\nMODEL PREDICTION:")
    print(f"  Predicted Health Class: {pred_class.upper()}")
    print("\nPROBABILITIES:")
    for cls_name in ["healthy", "pale", "dried"]:
        print(f"  {cls_name.capitalize():<8}: {prob_dict.get(cls_name, 0.0):.4f} ({prob_dict.get(cls_name, 0.0)*100:.1f}%)")
        
    print(f"\nCONFIDENCE:\n  {confidence * 100:.1f}%")

    if ground_truth and ground_truth.strip():
        gt = ground_truth.strip().lower()
        is_correct = (pred_class == gt)
        print(f"\nGROUND TRUTH:\n  {gt.capitalize()}")
        print(f"\nRESULT:\n  {'CORRECT' if is_correct else 'INCORRECT'}")
    else:
        print("\nGROUND TRUTH:\n  UNKNOWN")
        print("\nRESULT:\n  UNVERIFIED (Ground truth not provided)")

    print("--------------------------------------------------\n")

    return {
        "image_path": image_path,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": prob_dict,
        "ground_truth": ground_truth,
        "correct": (pred_class == ground_truth.strip().lower()) if ground_truth else None
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 Hibiscus Health Classifier Single-Image Predictor")
    parser.add_argument("--image", type=str, required=True, help="Path to input leaf image")
    parser.add_argument("--ground_truth", type=str, default="", help="Optional ground-truth label (healthy/pale/dried)")
    
    args = parser.parse_args()
    predict_single_image(args.image, args.ground_truth)
