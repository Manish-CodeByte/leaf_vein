import os
import sys
import json
import joblib
import cv2
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

from ImagePreprocessing.preprocessing import preprocess_image
from Identification.identify import identify_species
from Identification.Features.health_feature_extractor import extract_all_health_features
from Identification.Features.severity_analyzer import SeverityAnalyzer
from recommendation_engine import FertilizerRecommendationEngine

class UnifiedLeafHealthPipeline:
    """
    Unified Hierarchical Leaf Health & Nutrient Analysis Pipeline (Phases 1-4).
    
    Flow:
      IMAGE 
        ↓ 
      Phase 0 Preprocessing
        ↓
      Phase 1 Species Identification (Rosa-sinensis Gate)
        ↓ [If Rejected: STOP & Report "Not a Rosa-sinensis leaf"]
      Phase 2 Health Classification (Healthy vs Unhealthy)
        ↓ [If Healthy: STOP & Report "Healthy Rosa-sinensis leaf"]
      Phase 3 Nutrient Deficiency Classification (Multiclass)
        ↓
      Phase 4 Visual Severity Estimation
        ↓
      Phase 4 Rule-Based Fertilizer Recommendation Engine
    """
    
    def __init__(self):
        # Load Phase 2 Binary Health Model
        p2_model_p  = os.path.join(BASE_DIR, "model", "best_phase2_health_model.pkl")
        p2_scaler_p = os.path.join(BASE_DIR, "model", "phase2_health_scaler.pkl")
        p2_names_p  = os.path.join(BASE_DIR, "model", "phase2_health_feature_names.json")
        
        self.p2_model = joblib.load(p2_model_p) if os.path.exists(p2_model_p) else None
        self.p2_scaler = joblib.load(p2_scaler_p) if os.path.exists(p2_scaler_p) else None
        if os.path.exists(p2_names_p):
            with open(p2_names_p, "r") as f:
                self.p2_names = json.load(f)
        else:
            self.p2_names = None
        
        # Load Phase 3 Nutrient Model (If available)
        p3_model_p  = os.path.join(BASE_DIR, "model", "best_nutrient_model.pkl")
        p3_scaler_p = os.path.join(BASE_DIR, "model", "nutrient_scaler.pkl")
        p3_names_p  = os.path.join(BASE_DIR, "model", "nutrient_feature_names.json")
        
        self.p3_model = joblib.load(p3_model_p) if os.path.exists(p3_model_p) else None
        self.p3_scaler = joblib.load(p3_scaler_p) if os.path.exists(p3_scaler_p) else None
        if os.path.exists(p3_names_p):
            with open(p3_names_p, "r") as f:
                self.p3_names = json.load(f)
        else:
            self.p3_names = None
        
        # Load Phase 4 Analyzers
        self.severity_analyzer = SeverityAnalyzer()
        self.rec_engine = FertilizerRecommendationEngine()

    def predict(self, image_path):
        rel_path = os.path.relpath(image_path, BASE_DIR) if os.path.isabs(image_path) else image_path
        
        # Exception Handling 1: Missing Image
        if not os.path.exists(image_path):
            return self._build_result(rel_path, "MISSING_IMAGE", 0.0, "ERROR", 0.0, "N/A", 0.0, "N/A", 0.0, "Error: Image file does not exist.")
            
        # Exception Handling 2: Corrupted Image
        img_check = cv2.imread(image_path)
        if img_check is None:
            return self._build_result(rel_path, "CORRUPTED_IMAGE", 0.0, "ERROR", 0.0, "N/A", 0.0, "N/A", 0.0, "Error: Image file is corrupted or unreadable.")
            
        # Phase 0 & Phase 1: Preprocessing & Species Gate
        p1_res = identify_species(image_path)
        if isinstance(p1_res, tuple):
            is_hibiscus, stg1_conf, msg = p1_res
            stg1_pred = "Rosa-sinensis" if is_hibiscus else "Non-Hibiscus"
        else:
            is_hibiscus = p1_res.get("is_hibiscus", False)
            stg1_pred   = p1_res.get("species", "Non-Hibiscus")
            stg1_conf   = float(p1_res.get("confidence", 0.0))
        
        # Gate 1: If rejected by Phase 1 species gate
        if not is_hibiscus:
            return self._build_result(
                rel_path, stg1_pred, stg1_conf, 
                "BYPASSED", 0.0, "BYPASSED", 0.0, "N/A", 0.0, 
                "REJECTED: Not a Rosa-sinensis leaf. Bypassed health & nutrient classification."
            )
            
        # Extract 47-dimensional Health Features
        fdict, fvector, fnames = extract_all_health_features(image_path)
        if fvector is None or self.p2_model is None:
            return self._build_result(rel_path, stg1_pred, stg1_conf, "ERROR", 0.0, "N/A", 0.0, "N/A", 0.0, "Error: Feature extraction failed.")
            
        flat_fdict = {fname: float(val) for fname, val in zip(fnames, fvector)}
        
        # Phase 2: Binary Health Classification (Healthy vs Unhealthy)
        p2_feats = [flat_fdict[fname] for fname in self.p2_names]
        p2_scaled = self.p2_scaler.transform([p2_feats])
        
        health_pred = self.p2_model.predict(p2_scaled)[0]
        health_conf = float(np.max(self.p2_model.predict_proba(p2_scaled))) if hasattr(self.p2_model, "predict_proba") else 1.0
        
        # Gate 2: If Phase 2 determines Healthy
        if health_pred.lower() == "healthy":
            rec = self.rec_engine.get_recommendation("healthy", "HEALTHY", confidence=health_conf, visual_symptoms=flat_fdict)
            return self._build_result(
                rel_path, stg1_pred, stg1_conf,
                "healthy", health_conf, "BYPASSED", 0.0, "HEALTHY", 0.0130,
                rec["recommended_nutrient_category"] + " — " + rec["general_corrective_action"]
            )
            
        # Phase 3 & 4: Unhealthy Branch -> Nutrient Deficiency & Severity Analysis
        if self.p3_model is not None and self.p3_scaler is not None:
            p3_feats = [flat_fdict[fname] for fname in self.p3_names]
            p3_scaled = self.p3_scaler.transform([p3_feats])
            nut_pred = self.p3_model.predict(p3_scaled)[0]
            nut_conf = float(np.max(self.p3_model.predict_proba(p3_scaled))) if hasattr(self.p3_model, "predict_proba") else 1.0
        else:
            nut_pred = "Nutrient diagnosis unavailable — validated nutrient-labelled data is required."
            nut_conf = 0.0
            
        # Phase 4 Severity Analysis
        sev_res = self.severity_analyzer.analyze_severity(flat_fdict)
        sev_class = sev_res["severity_class"]
        sev_score = sev_res["severity_score"]
        
        # Phase 4 Fertilizer Recommendation
        rec = self.rec_engine.get_recommendation(nut_pred, sev_class, confidence=nut_conf, visual_symptoms=flat_fdict)
        rec_summary = f"Deficiency: {rec['detected_nutrient_condition']} | Category: {rec['recommended_nutrient_category']} | Action: {rec['general_corrective_action']}"
        
        return self._build_result(
            rel_path, stg1_pred, stg1_conf,
            "unhealthy", health_conf,
            nut_pred, nut_conf,
            sev_class, sev_score,
            rec_summary
        )

    def _build_result(self, img, stg1_p, stg1_c, h_p, h_c, n_p, n_c, sev, sev_s, rec):
        return {
            "image": img,
            "stage1_prediction": stg1_p,
            "stage1_confidence": round(float(stg1_c), 4),
            "health_prediction": h_p,
            "health_confidence": round(float(h_c), 4),
            "nutrient_prediction": n_p,
            "nutrient_confidence": round(float(n_c), 4),
            "severity": sev,
            "severity_score": round(float(sev_s), 4),
            "recommendation": rec
        }

def run_functional_tests():
    print("==================================================")
    print("UNIFIED PHASES 1-4 PIPELINE FUNCTIONAL TESTS")
    print("==================================================")
    
    pipeline = UnifiedLeafHealthPipeline()
    test_rows = []
    
    test_samples = [
        # Healthy
        ("dataset/test/healthy/healthy_test_01.jpg", "Healthy Leaf"),
        # Pale
        ("dataset/test/pale/pale_test_01.jpg", "Unhealthy Leaf (Pale)"),
        # Dried
        ("dataset/test/dried/dried_test_01.jpg", "Unhealthy Leaf (Dried)"),
        # Healthy 2
        ("dataset/test/healthy/healthy_test_02.jpg", "Healthy Leaf 2"),
        # Missing File Exception
        ("dataset/missing_leaf.jpg", "Missing File Exception"),
    ]
    
    for path, desc in test_samples:
        print(f"\nTesting Case [{desc}]: {path}")
        res = pipeline.predict(path)
        test_rows.append(res)
        print(f"  Stage 1 Species     : {res['stage1_prediction']} (Conf: {res['stage1_confidence']})")
        print(f"  Stage 2 Health      : {res['health_prediction']} (Conf: {res['health_confidence']})")
        print(f"  Stage 3 Nutrient    : {res['nutrient_prediction']} (Conf: {res['nutrient_confidence']})")
        print(f"  Stage 4 Severity    : {res['severity']} (Score: {res['severity_score']})")
        print(f"  Recommendation      : {res['recommendation'][:100]}...")
        
    df_audit = pd.DataFrame(test_rows)
    audit_csv_path = os.path.join(BASE_DIR, "outputs", "final_pipeline_predictions.csv")
    df_audit.to_csv(audit_csv_path, index=False)
    print(f"\n[OK] Saved final pipeline audit CSV to: {os.path.relpath(audit_csv_path, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    run_functional_tests()
