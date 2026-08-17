import os
import sys
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(BASE_DIR)

class SeverityAnalyzer:
    """
    Transparent Research Prototype Visual Severity Analyzer.
    
    Computes a deterministic, feature-driven 'visual severity estimate' 
    for leaf nutrient deficiency based on physically measured visual symptoms:
      1. Chlorosis Area Ratio (Yellowing)
      2. Necrosis Area Ratio (Browning/Tissue Death)
      3. Total Discoloration & Affected Leaf Area Ratio
      4. Healthy Green Area Ratio
      5. Vein Degradation / Density Shifts
      
    This score represents VISUAL SYMPTOM SEVERITY and is explicitly NOT 
    derived from classifier prediction confidence.
    """
    
    def __init__(self, mild_thresh=0.05, mod_thresh=0.25, severe_thresh=0.60):
        self.mild_thresh = mild_thresh
        self.mod_thresh = mod_thresh
        self.severe_thresh = severe_thresh

    def analyze_severity(self, feature_dict_or_vector, feature_names=None):
        """
        Analyzes feature dictionary or vector and computes symptom severity.
        """
        if isinstance(feature_dict_or_vector, (list, np.ndarray)) and feature_names is not None:
            fdict = {fname: float(val) for fname, val in zip(feature_names, feature_dict_or_vector)}
        elif isinstance(feature_dict_or_vector, dict):
            fdict = feature_dict_or_vector
        else:
            raise ValueError("Must provide either a feature dictionary or a feature vector with feature_names.")
            
        green_ratio = float(fdict.get("green_area_ratio", 1.0))
        yellow_ratio = float(fdict.get("yellow_area_ratio", 0.0))
        brown_ratio = float(fdict.get("brown_area_ratio", 0.0))
        discoloration_ratio = float(fdict.get("discoloration_ratio", 0.0))
        
        vein_density = float(fdict.get("vein_density", 0.05))
        vein_thick_mean = float(fdict.get("vein_thickness_mean", 2.5))
        cp_ratio = float(fdict.get("central_peripheral_density_ratio", 1.0))
        
        # 1. Primary Discoloration & Affected Leaf Area Computation
        affected_area_ratio = min(1.0, max(0.0, 1.0 - green_ratio))
        chlorosis_ratio = min(1.0, max(0.0, yellow_ratio + discoloration_ratio * 0.5))
        
        # Weighted symptom formulation:
        # Necrosis (browning) is weighted 1.5x due to irreversible tissue death
        symptom_base = (yellow_ratio * 0.70) + (brown_ratio * 1.50) + (affected_area_ratio * 0.30)
        
        # 2. Vein Structural Penalty
        vein_penalty = 0.0
        if vein_density < 0.01:
            vein_penalty += 0.10
        elif vein_density > 0.15:
            vein_penalty += 0.05
            
        severity_score = float(np.clip(symptom_base + vein_penalty, 0.0, 1.0))
        
        # Determine Severity Class based on configurable thresholds
        if severity_score < self.mild_thresh:
            severity_class = "HEALTHY"
        elif severity_score < self.mod_thresh:
            severity_class = "MILD"
        elif severity_score < self.severe_thresh:
            severity_class = "MODERATE"
        else:
            severity_class = "SEVERE"
            
        return {
            "severity_score": round(severity_score, 4),
            "severity_class": severity_class,
            "severity_label_type": "visual_severity_estimate",
            "affected_area_ratio": round(affected_area_ratio, 4),
            "chlorosis_ratio": round(chlorosis_ratio, 4),
            "brown_area_ratio": round(brown_ratio, 4),
            "green_area_ratio": round(green_ratio, 4),
            "vein_density": round(vein_density, 4),
            "vein_thickness_mean": round(vein_thick_mean, 4),
            "central_peripheral_density_ratio": round(cp_ratio, 4)
        }

def test_severity_analyzer():
    analyzer = SeverityAnalyzer()
    
    # Test Healthy Case
    h_dict = {"green_area_ratio": 0.98, "yellow_area_ratio": 0.01, "brown_area_ratio": 0.0, "discoloration_ratio": 0.01, "vein_density": 0.05}
    res_h = analyzer.analyze_severity(h_dict)
    print("Healthy Case Test:", res_h)
    
    # Test Mild Chlorosis Case
    m_dict = {"green_area_ratio": 0.85, "yellow_area_ratio": 0.10, "brown_area_ratio": 0.0, "discoloration_ratio": 0.10, "vein_density": 0.04}
    res_m = analyzer.analyze_severity(m_dict)
    print("Mild Case Test:", res_m)
    
    # Test Moderate Case
    mod_dict = {"green_area_ratio": 0.60, "yellow_area_ratio": 0.35, "brown_area_ratio": 0.03, "discoloration_ratio": 0.38, "vein_density": 0.03}
    res_mod = analyzer.analyze_severity(mod_dict)
    print("Moderate Case Test:", res_mod)
    
    # Test Severe Necrosis Case
    sev_dict = {"green_area_ratio": 0.10, "yellow_area_ratio": 0.40, "brown_area_ratio": 0.45, "discoloration_ratio": 0.85, "vein_density": 0.005}
    res_sev = analyzer.analyze_severity(sev_dict)
    print("Severe Case Test:", res_sev)

if __name__ == "__main__":
    test_severity_analyzer()
