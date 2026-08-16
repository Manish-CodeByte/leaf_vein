import os
import sys
import argparse
import json
import joblib
import datetime
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

from Identification.identify import identify_species
from Identification.Features.health_feature_extractor import extract_all_health_features

def load_system_artifacts():
    stg1_path = os.path.join(BASE_DIR, "Identification", "Features", "models", "hibiscus_classifier.pkl")
    stg2_path = os.path.join(BASE_DIR, "model", "best_health_feature_model.pkl")
    scaler_path = os.path.join(BASE_DIR, "model", "health_feature_scaler.pkl")
    names_path = os.path.join(BASE_DIR, "model", "health_feature_names.json")

    missing = []
    for p in [stg1_path, stg2_path, scaler_path, names_path]:
        if not os.path.exists(p):
            missing.append(p)

    if missing:
        print(f"[!] ERROR: Missing system artifact(s): {missing}")
        sys.exit(1)

    stg2_model = joblib.load(stg2_path)
    scaler = joblib.load(scaler_path)
    with open(names_path, "r") as f:
        used_feature_cols = json.load(f)

    return stg2_model, scaler, used_feature_cols, {
        "stage1_model": stg1_path,
        "stage2_model": stg2_path,
        "scaler": scaler_path,
        "feature_names": names_path
    }

def log_prediction(image_path, s1_pred, s1_conf, s1_dec, s2_pred, s2_conf, final_result):
    log_csv = os.path.join(BASE_DIR, "outputs", "final_prediction_log.csv")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    row = {
        "timestamp": timestamp,
        "image_path": os.path.relpath(image_path, BASE_DIR) if os.path.isabs(image_path) else image_path,
        "stage1_prediction": s1_pred,
        "stage1_confidence": round(float(s1_conf), 4) if s1_conf is not None else None,
        "stage1_decision": s1_dec,
        "stage2_prediction": s2_pred,
        "stage2_confidence": round(float(s2_conf), 4) if s2_conf is not None else "BYPASSED",
        "final_result": final_result
    }

    df_row = pd.DataFrame([row])
    if not os.path.exists(log_csv):
        df_row.to_csv(log_csv, index=False)
    else:
        df_row.to_csv(log_csv, mode='a', header=False, index=False)

def log_feature_vector(image_path, predicted_class, confidence, feature_dict, feature_names, vector):
    feat_csv = os.path.join(BASE_DIR, "outputs", "prediction_features.csv")
    
    row = {
        "image_path": os.path.relpath(image_path, BASE_DIR) if os.path.isabs(image_path) else image_path,
        "predicted_class": predicted_class,
        "confidence": round(float(confidence), 4) if confidence is not None else None
    }
    
    for name, val in zip(feature_names, vector):
        row[name] = float(val)

    df_row = pd.DataFrame([row])
    if not os.path.exists(feat_csv):
        df_row.to_csv(feat_csv, index=False)
    else:
        df_row.to_csv(feat_csv, mode='a', header=False, index=False)

def predict_single_image(image_path, verbose=True):
    if verbose:
        print("==================================================")
        print("TWO-STAGE ROSA-SINENSIS HEALTH CLASSIFICATION SYSTEM")
        print("==================================================")
        print(f"Target Image: {image_path}")

    # Robust File Verification
    if not os.path.exists(image_path):
        err_msg = f"[!] ERROR: Image file not found at {image_path}"
        if verbose:
            print(err_msg)
        return {"success": False, "error": err_msg}

    # Load System Artifacts
    stg2_model, scaler, used_feature_cols, artifact_paths = load_system_artifacts()

    # --- STAGE 1: HIBISCUS SPECIES IDENTIFICATION ---
    if verbose:
        print("\n--- STAGE 1: HIBISCUS IDENTIFICATION ---")

    try:
        is_hibiscus, stage1_conf, stage1_msg = identify_species(image_path)
    except Exception as e:
        err_msg = f"[!] ERROR: Stage 1 species identification failed: {str(e)}"
        if verbose:
            print(err_msg)
        return {"success": False, "error": err_msg}

    stage1_pred = "Hibiscus" if is_hibiscus else "Non-Hibiscus"
    stage1_dec = "ACCEPTED" if is_hibiscus else "REJECTED"

    if verbose:
        print(f"Prediction : {stage1_pred}")
        print(f"Confidence : {stage1_conf:.4f}")
        print(f"Decision   : {stage1_dec}")

    if not is_hibiscus:
        final_result = "Not a Rosa-sinensis leaf (Pipeline Terminated)"
        if verbose:
            print(f"\n==================================================")
            print(f"FINAL RESULT: {final_result}")
            print("==================================================")

        log_prediction(image_path, stage1_pred, stage1_conf, stage1_dec, "BYPASSED", None, final_result)
        return {
            "success": True,
            "stage1_decision": stage1_dec,
            "stage1_prediction": stage1_pred,
            "stage1_confidence": stage1_conf,
            "stage2_decision": "BYPASSED",
            "final_result": final_result
        }

    # --- STAGE 2: VISUAL HEALTH CONDITION CLASSIFICATION ---
    if verbose:
        print("\n--- STAGE 2: VISUAL HEALTH CLASSIFICATION ---")
        print("Extracting 47-dimensional leaf vein & health features...")

    try:
        grouped_dict, vector, feat_names = extract_all_health_features(image_path)
    except Exception as e:
        err_msg = f"[!] ERROR: Stage 2 feature extraction failed: {str(e)}"
        if verbose:
            print(err_msg)
        return {"success": False, "error": err_msg}

    if vector is None or grouped_dict is None:
        err_msg = f"[!] ERROR: Preprocessing/Segmentation failed for {image_path}"
        if verbose:
            print(err_msg)
        return {"success": False, "error": err_msg}

    sub_indices = [feat_names.index(c) for c in used_feature_cols]
    vec_sub = vector[sub_indices].reshape(1, -1)
    vec_sub_scaled = scaler.transform(vec_sub)

    stage2_pred = stg2_model.predict(vec_sub_scaled)[0]
    if hasattr(stg2_model, "predict_proba"):
        probs = stg2_model.predict_proba(vec_sub_scaled)[0]
        stage2_conf = float(np.max(probs))
    else:
        stage2_conf = None

    final_result = f"Rosa-sinensis Leaf — Visual Condition: {stage2_pred.upper()}"

    if verbose:
        print(f"Predicted Condition : {stage2_pred.upper()}")
        if stage2_conf is not None:
            print(f"Stage 2 Confidence  : {stage2_conf*100:.2f}% ({stage2_conf:.4f})")
        print("\nFeature Groups Analyzed:")
        print("  - Shape Features          (8 features)")
        print("  - Colour Features         (18 features)")
        print("  - Texture Features        (10 LBP features)")
        print("  - Vein Architecture       (7 features: density, thickness, distribution)")
        print("  - Surface Discoloration   (4 area ratio features)")
        print(f"\n==================================================")
        print(f"FINAL RESULT: {final_result}")
        print("==================================================")

    # Save Traceability Logs
    log_prediction(image_path, stage1_pred, stage1_conf, stage1_dec, stage2_pred, stage2_conf, final_result)
    log_feature_vector(image_path, stage2_pred, stage2_conf, grouped_dict, feat_names, vector)

    return {
        "success": True,
        "stage1_decision": stage1_dec,
        "stage1_prediction": stage1_pred,
        "stage1_confidence": stage1_conf,
        "stage2_prediction": stage2_pred,
        "stage2_confidence": stage2_conf,
        "final_result": final_result
    }

def main():
    parser = argparse.ArgumentParser(description="Two-Stage Rosa-sinensis Leaf Health Classification System")
    parser.add_argument("--image", type=str, required=True, help="Path to input leaf image file")
    args = parser.parse_args()

    predict_single_image(args.image, verbose=True)

if __name__ == "__main__":
    main()
