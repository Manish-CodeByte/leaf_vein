import os
import sys

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

class FertilizerRecommendationEngine:
    """
    Transparent Rule-Based Fertilizer & Action Recommendation Engine 
    for Rosa-sinensis Leaf Health Research.
    
    Translates detected nutrient condition, visual symptom severity, 
    and classifier confidence into traceable horticultural recommendations.
    
    SAFETY RULE: Does NOT output arbitrary chemical dose calculations. 
    Outputs general corrective guidance, monitoring advice, and laboratory confirmation disclaimers.
    """
    
    def __init__(self, low_confidence_threshold=0.50):
        self.low_confidence_threshold = low_confidence_threshold

    def get_recommendation(self, nutrient_prediction, severity_class, confidence=1.0, visual_symptoms=None):
        """
        Generates structured, traceable recommendation dictionary.
        
        Parameters:
            nutrient_prediction (str): 'healthy', 'nitrogen_deficient', 'phosphorus_deficient', 
                                       'potassium_deficient', 'iron_deficient', or 'unhealthy'
            severity_class (str): 'HEALTHY', 'MILD', 'MODERATE', 'SEVERE'
            confidence (float): Classifier probability score (0.0 to 1.0)
            visual_symptoms (dict, optional): Measured visual symptom ratios
        """
        pred_clean = str(nutrient_prediction).lower().replace(" ", "_")
        sev_clean  = str(severity_class).upper()
        conf_val   = float(confidence)
        
        # Base Traceability Record
        trace_id = f"RULE_PRED={pred_clean.upper()}_SEV={sev_clean}_CONF={conf_val:.2f}"
        
        # Default disclaimer required for all recommendations
        disclaimer = (
            "NOTICE: This recommendation is a research decision-support estimate based on visual leaf symptoms. "
            "Always confirm nutrient status with professional soil or leaf tissue analysis (ICP-OES) before "
            "applying chemical fertilizers. Follow manufacturer label instructions and local agricultural guidance."
        )
        
        # Safety Fallback: If Phase 3 prediction is unavailable or untrained
        if any(k in pred_clean for k in ["unavailable", "not_trained", "insufficient", "bypassed", "error"]) or conf_val <= 0.0:
            fallback_msg = "Nutrient-specific recommendation unavailable. Confirm nutrient status using soil/tissue testing."
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": "Nutrient Diagnosis Unavailable",
                "severity_level": sev_clean,
                "recommended_nutrient_category": "None (Awaiting Laboratory Confirmation)",
                "general_corrective_action": fallback_msg,
                "monitoring_recommendation": "Perform ICP-OES leaf tissue testing or soil elemental testing.",
                "warning_disclaimer": disclaimer,
                "confidence_warning": "Phase 3 model not trained on validated physical samples."
            }
        
        # Check low confidence warning
        low_conf_warning = None
        if conf_val < self.low_confidence_threshold:
            low_conf_warning = (
                f"LOW CONFIDENCE WARNING ({conf_val*100:.1f}%): Classifier confidence is low. "
                "Re-examine leaf sample or consult a plant pathologist before taking corrective action."
            )
            
        # Rule 0: Healthy Condition
        if pred_clean == "healthy" or sev_clean == "HEALTHY":
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": "Healthy (No Stress Detected)",
                "severity_level": "HEALTHY",
                "recommended_nutrient_category": "Standard Balanced Maintenance (e.g., 10-10-10 or 20-20-20 NPK)",
                "general_corrective_action": "Maintain current watering, soil pH (6.0 - 6.5), and balanced fertilization schedule.",
                "monitoring_recommendation": "Inspect canopy bi-weekly for early signs of chlorosis or pest infestation.",
                "warning_disclaimer": disclaimer,
                "confidence_warning": low_conf_warning
            }
            
        # Rule 1: Nitrogen Deficiency (-N)
        elif "nitrogen" in pred_clean:
            if sev_clean == "MILD":
                action = "Apply a mild, balanced water-soluble high-nitrogen fertilizer (e.g., NPK 15-5-10 or organic blood meal/fish emulsion)."
                monitoring = "Monitor lower and middle canopy leaves over 7-14 days for regreening."
            elif sev_clean == "MODERATE":
                action = "Apply a nitrogen-containing fertilizer according to product label recommendations. Avoid over-application to prevent foliage burn."
                monitoring = "Monitor new leaf expansion and chlorosis progression weekly."
            else: # SEVERE
                action = "Promptly apply an appropriate nitrogen fertilizer source per product label instructions. Inspect root system for compaction or waterlogging."
                monitoring = "Monitor daily for new leaf emergence; prune severely necrotic non-functional tissue."
                
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": "Nitrogen Deficiency (-N)",
                "severity_level": sev_clean,
                "recommended_nutrient_category": "Nitrogen Supplement (High N Nitrogen-Rich Fertilizer)",
                "general_corrective_action": action,
                "monitoring_recommendation": monitoring,
                "warning_disclaimer": disclaimer,
                "confidence_warning": low_conf_warning
            }
            
        # Rule 2: Phosphorus Deficiency (-P)
        elif "phosphorus" in pred_clean:
            if sev_clean == "MILD":
                action = "Apply a mild phosphorus-rich fertilizer (e.g., bone meal or high-P liquid formulation)."
                monitoring = "Check stem pigmentation (purpling) and root health."
            elif sev_clean == "MODERATE":
                action = "Apply a balanced high-phosphorus fertilizer per product label. Verify soil pH (phosphorus is bound in overly acidic or alkaline soils)."
                monitoring = "Monitor lower leaves for bronzing/purpling symptoms over 14 days."
            else: # SEVERE
                action = "Correct soil pH if outside 6.0-6.8 range and apply water-soluble phosphate amendment per label instructions."
                monitoring = "Inspect root development and overall plant vigor."
                
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": "Phosphorus Deficiency (-P)",
                "severity_level": sev_clean,
                "recommended_nutrient_category": "Phosphorus Supplement (High P / Bone Meal / Phosphate Formulation)",
                "general_corrective_action": action,
                "monitoring_recommendation": monitoring,
                "warning_disclaimer": disclaimer,
                "confidence_warning": low_conf_warning
            }

        # Rule 3: Potassium Deficiency (-K)
        elif "potassium" in pred_clean:
            if sev_clean == "MILD":
                action = "Apply potassium-containing fertilizer (e.g., potassium sulfate or kelp meal)."
                monitoring = "Monitor leaf margins (edges) for chlorosis or scorching."
            elif sev_clean == "MODERATE":
                action = "Apply a potassium-rich fertilizer per product label. Ensure adequate irrigation to assist nutrient uptake."
                monitoring = "Monitor margin necrosis progression on mature leaves weekly."
            else: # SEVERE
                action = "Apply soluble potassium sulfate per product label. Prune severely scorched, non-photosynthetic leaves."
                monitoring = "Monitor stem strength, drought resistance, and margin necrosis."
                
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": "Potassium Deficiency (-K)",
                "severity_level": sev_clean,
                "recommended_nutrient_category": "Potassium Supplement (High K / Potassium Sulfate / Muriate of Potash)",
                "general_corrective_action": action,
                "monitoring_recommendation": monitoring,
                "warning_disclaimer": disclaimer,
                "confidence_warning": low_conf_warning
            }

        # Rule 4: Iron Deficiency (-Fe)
        elif "iron" in pred_clean:
            if sev_clean == "MILD":
                action = "Apply a chelated iron foliar spray (e.g., Fe-EDTA or Fe-DTPA) per product label."
                monitoring = "Monitor young upper canopy leaves for regreening within 5-7 days."
            elif sev_clean == "MODERATE":
                action = "Apply chelated iron (Fe-EDDHA for alkaline soils) to soil drench and foliar spray. Check soil pH (iron is locked above pH 6.8)."
                monitoring = "Monitor interveinal chlorosis on newly emerging shoots bi-weekly."
            else: # SEVERE
                action = "Acidify soil substrate if pH > 7.0 and drench with chelated iron per label instructions."
                monitoring = "Monitor young shoot growth for bleaching or tissue necrosis."
                
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": "Iron Deficiency (-Fe)",
                "severity_level": sev_clean,
                "recommended_nutrient_category": "Iron Chelate Supplement (Foliar / Drench Fe-EDTA / Fe-EDDHA)",
                "general_corrective_action": action,
                "monitoring_recommendation": monitoring,
                "warning_disclaimer": disclaimer,
                "confidence_warning": low_conf_warning
            }

        # Rule 5: Generic Unhealthy Condition Fallback
        else:
            return {
                "traceability_id": trace_id,
                "detected_nutrient_condition": f"General Plant Stress ({pred_clean})",
                "severity_level": sev_clean,
                "recommended_nutrient_category": "Balanced Complete Micronutrient & NPK Blend",
                "general_corrective_action": "Inspect plant for improper watering, root stress, soil pH imbalance, or light deficiency.",
                "monitoring_recommendation": "Perform detailed soil and leaf tissue testing to identify specific elemental deficiencies.",
                "warning_disclaimer": disclaimer,
                "confidence_warning": low_conf_warning
            }

def run_unit_tests():
    print("==================================================")
    print("FERTILIZER RECOMMENDATION ENGINE UNIT TESTS")
    print("==================================================")
    
    engine = FertilizerRecommendationEngine()
    
    # Test 1: Healthy
    res1 = engine.get_recommendation("healthy", "HEALTHY", confidence=0.99)
    print("Test 1 (Healthy):", res1["detected_nutrient_condition"], "|", res1["recommended_nutrient_category"])
    assert "Healthy" in res1["detected_nutrient_condition"]
    
    # Test 2: Moderate Nitrogen Deficiency
    res2 = engine.get_recommendation("nitrogen_deficient", "MODERATE", confidence=0.95)
    print("Test 2 (Moderate -N):", res2["detected_nutrient_condition"], "|", res2["recommended_nutrient_category"])
    assert "Nitrogen" in res2["detected_nutrient_condition"]
    assert res2["severity_level"] == "MODERATE"
    
    # Test 3: Severe Iron Deficiency
    res3 = engine.get_recommendation("iron_deficient", "SEVERE", confidence=0.92)
    print("Test 3 (Severe -Fe):", res3["detected_nutrient_condition"], "|", res3["recommended_nutrient_category"])
    assert "Iron" in res3["detected_nutrient_condition"]
    assert res3["severity_level"] == "SEVERE"
    
    # Test 4: Low Confidence Case
    res4 = engine.get_recommendation("potassium_deficient", "MILD", confidence=0.42)
    print("Test 4 (Low Conf -K): Warning:", res4["confidence_warning"] is not None)
    assert res4["confidence_warning"] is not None

    # Test 5: Fallback Untrained Case
    res5 = engine.get_recommendation("Nutrient diagnosis unavailable — validated nutrient-labelled data is required.", "MODERATE", confidence=0.0)
    print("Test 5 (Fallback): Action:", res5["general_corrective_action"])
    assert "Nutrient-specific recommendation unavailable" in res5["general_corrective_action"]
    
    print("\n[OK] ALL 5 UNIT TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_unit_tests()
