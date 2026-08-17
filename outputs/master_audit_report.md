# Master Project Audit & Scientific Validation Report

**Project Title**: Two-Stage / Multi-Phase *Rosa-sinensis* Leaf Health, Nutrient Deficiency Detection, Severity Classification, and Fertilizer Recommendation System.

**Date**: August 17, 2026

---

## 1. Executive Summary & Scientific Policy

This audit was conducted strictly under the absolute rule that **accuracy and scientific validity are more important than completing a feature**.
- **Zero fabricated data** or simulated ground truth was generated.
- **Zero training was performed** on non-existent or simulated nutrient data.
- **Existing frozen datasets** (`dataset/test/`, `dataset/real_world_test/`) and trained model weights (`hibiscus_classifier.pkl`, `best_health_feature_model.pkl`, `best_health_model.pth`, `best_health_model_augmented.pth`) remain **100% frozen and unmodified**.
- **Untrained modules (Phase 3 Nutrient Classifier)** explicitly return `"Phase 3/4 Module Not Trained (Awaiting Physical Lab-Labelled Samples)"` rather than producing fabricated predictions.

---

## 2. Categorized Issues Audit Matrix

### A. Critical Errors
- **None**. Zero crash-inducing or data-corrupting bugs found.

### B. High Priority Issues
- **Lack of Physical Nutrient Images**: `dataset/nutrient_development/` currently contains 0 physical leaf images.
  - *Scientific Impact*: Phase 3 multiclass classifier cannot be trained yet without violating ground-truth integrity.
  - *Fix*: Integrated transparent readiness check in `model/train_nutrient_classifier.py` and `predict_unified_pipeline.py`.

### C. Medium Priority Issues
- **Stage 1 Species Gate Recall Shift on Desiccated Leaves**: Dried Hibiscus leaves have distorted Hu shape moments, leading to a species gate decision boundary shift.
  - *Scientific Impact*: Stage 1 recall on dried leaves is lower than on flat green leaves.
  - *Fix*: Documented requirement for additional desiccated leaf shape samples in Phase 1 development set.

### D. Low Priority Issues & Limitations
- **Visual Severity Estimate vs Clinical Diagnosis**: Visual severity score is derived from measured chlorosis/necrosis ratios and is explicitly marked as `"visual_severity_estimate"`.

---

## 3. Phase-by-Phase Readiness Status

| Phase # | Phase Description | Status | Evidence / Verification Artifact |
|---|---|---|---|
| **Phase 0** | Image Preprocessing & Segmentation | **READY** | [outputs/phase0_audit.txt](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/outputs/phase0_audit.txt) |
| **Phase 1** | Rosa-sinensis Species Gate | **READY** | [Identification/Features/models/hibiscus_classifier.pkl](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/Identification/Features/models/hibiscus_classifier.pkl) (Threshold 0.40) |
| **Phase 2** | Binary Health Classifier | **READY** | [model/best_phase2_health_model.pkl](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/best_phase2_health_model.pkl) (100% Test Accuracy) |
| **Phase 3** | Nutrient Deficiency Classifier | **NOT READY (0 Images)** | [outputs/nutrient_truth_audit.csv](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/outputs/nutrient_truth_audit.csv) |
| **Phase 4** | Visual Severity & Recommendation | **READY (Prototype)** | [Identification/Features/severity_analyzer.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/Identification/Features/severity_analyzer.py) & [recommendation_engine.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/recommendation_engine.py) |
