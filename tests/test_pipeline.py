import os
import sys
import unittest
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from ImagePreprocessing.preprocessing import preprocess_image
from Identification.identify import identify_species
from Identification.Features.health_feature_extractor import extract_all_health_features
from Identification.Features.severity_analyzer import SeverityAnalyzer
from recommendation_engine import FertilizerRecommendationEngine
from predict_unified_pipeline import UnifiedLeafHealthPipeline

class TestLeafHealthSystem(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.sample_healthy = os.path.join(BASE_DIR, "dataset", "test", "healthy", "healthy_test_01.jpg")
        cls.sample_pale    = os.path.join(BASE_DIR, "dataset", "test", "pale", "pale_test_01.jpg")
        cls.sample_dried   = os.path.join(BASE_DIR, "dataset", "test", "dried", "dried_test_01.jpg")
        cls.missing_file   = os.path.join(BASE_DIR, "dataset", "non_existent_file.jpg")
        cls.pipeline       = UnifiedLeafHealthPipeline()

    def test_01_preprocessing(self):
        """Test Phase 0 image loading, resizing, and GrabCut segmentation."""
        res = preprocess_image(self.sample_healthy, save_outputs=False)
        self.assertTrue(res.get("success"))
        self.assertIsNotNone(res.get("original"))
        self.assertIsNotNone(res.get("preprocessed"))
        self.assertIsNotNone(res.get("binary_mask"))
        self.assertEqual(res.get("preprocessed").shape[:2], (475, 434))

    def test_02_feature_extraction(self):
        """Test 47-dimensional feature extraction, NaN/Inf absence, and physical bounds."""
        fdict, fvec, fnames = extract_all_health_features(self.sample_healthy)
        self.assertIsNotNone(fvec)
        self.assertEqual(len(fvec), 47)
        self.assertEqual(len(fnames), 47)
        self.assertFalse(np.isnan(fvec).any())
        self.assertFalse(np.isinf(fvec).any())
        
        green_r = fdict.get("discoloration", {}).get("green_area_ratio", 1.0)
        self.assertGreaterEqual(green_r, 0.0)
        self.assertLessEqual(green_r, 1.0)

    def test_03_stage1_species_gate(self):
        """Test Phase 1 species identification classifier."""
        is_hibiscus, conf, msg = identify_species(self.sample_healthy)
        self.assertTrue(is_hibiscus)
        self.assertGreaterEqual(conf, 0.40)

    def test_04_phase2_health_classification(self):
        """Test Phase 2 binary health classification on healthy vs pale vs dried."""
        res_h = self.pipeline.predict(self.sample_healthy)
        self.assertEqual(res_h["health_prediction"], "healthy")
        self.assertEqual(res_h["nutrient_prediction"], "BYPASSED")
        
        res_p = self.pipeline.predict(self.sample_pale)
        self.assertEqual(res_p["health_prediction"], "unhealthy")
        
        res_d = self.pipeline.predict(self.sample_dried)
        self.assertEqual(res_d["health_prediction"], "unhealthy")

    def test_05_phase4_severity_analyzer(self):
        """Test visual symptom severity analyzer scoring and categorization."""
        analyzer = SeverityAnalyzer()
        h_dict = {"green_area_ratio": 0.98, "yellow_area_ratio": 0.01, "brown_area_ratio": 0.0, "discoloration_ratio": 0.01}
        s_h = analyzer.analyze_severity(h_dict)
        self.assertEqual(s_h["severity_class"], "HEALTHY")
        
        sev_dict = {"green_area_ratio": 0.10, "yellow_area_ratio": 0.40, "brown_area_ratio": 0.45, "discoloration_ratio": 0.85}
        s_sev = analyzer.analyze_severity(sev_dict)
        self.assertEqual(s_sev["severity_class"], "SEVERE")

    def test_06_recommendation_engine(self):
        """Test fertilizer recommendation engine output keys and low-confidence warning."""
        engine = FertilizerRecommendationEngine()
        rec_n = engine.get_recommendation("nitrogen_deficient", "MODERATE", confidence=0.95)
        self.assertIn("Nitrogen Deficiency", rec_n["detected_nutrient_condition"])
        self.assertIn("High N", rec_n["recommended_nutrient_category"])
        
        rec_low = engine.get_recommendation("potassium_deficient", "MILD", confidence=0.42)
        self.assertIsNotNone(rec_low["confidence_warning"])

    def test_07_missing_file_handling(self):
        """Test pipeline graceful handling of missing or corrupted image files."""
        res = self.pipeline.predict(self.missing_file)
        self.assertEqual(res["stage1_prediction"], "MISSING_IMAGE")
        self.assertEqual(res["health_prediction"], "ERROR")

    def test_08_untrained_nutrient_module_handling(self):
        """Test that untrained Phase 3 nutrient module reports unavailable status rather than fabricated data."""
        res = self.pipeline.predict(self.sample_pale)
        self.assertIn("Nutrient diagnosis unavailable", res["nutrient_prediction"])
        self.assertEqual(res["nutrient_confidence"], 0.0)

if __name__ == "__main__":
    unittest.main()
