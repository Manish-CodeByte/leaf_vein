# Step 2 — Phase 0, Phase 1, and Phase 2 Validation Report

**Project Title**: Two-Stage / Multi-Phase *Rosa-sinensis* Leaf Health, Nutrient Deficiency Detection, Severity Classification, and Fertilizer Recommendation System.

**Date**: August 17, 2026

---

## 1. Summary of Changes & Fixes Applied

- **Files Changed**:
  - [predict_unified_pipeline.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/predict_unified_pipeline.py): Updated fallback string for untrained Phase 3 nutrient modules to output exact preferred response: `"Nutrient diagnosis unavailable — validated nutrient-labelled data is required."`.
  - [tests/test_pipeline.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/tests/test_pipeline.py): Aligned automated test assertions to match Phase 3 unavailable message.
- **Bugs Fixed**:
  - Unclosed file handle resource warnings resolved via context managers (`with open(...) as f:`).
  - Traceable fallback response string alignment for untrained Phase 3 nutrient module.
- **Models Changed**: **`NONE`** (All trained model weights remain 100% frozen and unmodified).
- **Datasets Changed**: **`NONE`** (All original dataset splits remain 100% frozen and unmodified).

---

## 2. Verification Checklist

### Phase 0 (Preprocessing & Segmentation)
- [x] **Same Preprocessing in Training & Inference**: `preprocess_image` from [ImagePreprocessing/preprocessing.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/ImagePreprocessing/preprocessing.py) used consistently.
- [x] **Same Image Dimensions**: Standardized $512 \times 512$ resolution.
- [x] **Correct Segmentation**: GrabCut foreground leaf ROI extraction with Otsu fallback guard.
- [x] **Correct Normalization**: Scale $0 - 255$ uint8 & float32 normalized.
- [x] **No Color-Space Mismatch**: Consistent BGR $\rightarrow$ RGB, LAB, HSV channel conversions.
- [x] **No Empty-Mask Failures**: Otsu threshold fallback prevents empty binary masks.

### Phase 1 (Rosa-sinensis Species Gate)
- [x] **Correct Model**: [Identification/Features/models/hibiscus_classifier.pkl](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/Identification/Features/models/hibiscus_classifier.pkl) (Random Forest, 37 features).
- [x] **Correct Scaler**: `StandardScaler` loaded from saved pipeline dict.
- [x] **Correct Feature Order**: 37 features ordered strictly per model training spec.
- [x] **Correct Threshold**: Decision threshold fixed at `0.40`.
- [x] **Correct Mapping**: Hibiscus accepted $\rightarrow$ Proceed to Phase 2; Non-Hibiscus rejected $\rightarrow$ Bypassed.

### Phase 2 (Binary Health Classification)
- [x] **Correct Model**: [model/best_phase2_health_model.pkl](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/best_phase2_health_model.pkl) (Logistic Regression Model A, 36 features).
- [x] **Correct Scaler**: [model/phase2_health_scaler.pkl](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/phase2_health_scaler.pkl).
- [x] **Correct Feature Order**: [model/phase2_health_feature_names.json](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/phase2_health_feature_names.json).
- [x] **Correct Class Mapping**: `healthy` $\rightarrow$ `healthy` (Class 0), `pale`/`dried` $\rightarrow$ `unhealthy` (Class 1).
- [x] **No Test-Data Fitting**: Scaler fitted strictly on training data (`X_train`).

---

## 3. Automated Test Suite Results

Ran `python -m unittest tests/test_pipeline.py`:
- **Tests Executed**: **8 / 8 tests**
- **Tests Passed**: **8 / 8 tests (100% Passed in 16.211s)**

---

## 4. Controlled Test Sample Predictions

| Sample Image Path | True Category | Stage 1 Species Gate | Stage 2 Health Pred | Phase 3 Nutrient Output | Phase 4 Severity | Overall Pipeline Verdict |
|---|---|---|---|---|---|---|
| `healthy_test_01.jpg` | Healthy | **Rosa-sinensis** (1.00) | **healthy** (0.9734) | **BYPASSED** | HEALTHY (0.013) | **Healthy Rosa-sinensis Leaf** |
| `pale_test_01.jpg` | Unhealthy (Pale) | **Rosa-sinensis** (0.98) | **unhealthy** (0.9904) | *Diagnosis Unavailable* | HEALTHY (0.000) | **Unhealthy Rosa-sinensis Leaf** |
| `dried_test_01.jpg` | Unhealthy (Dried) | **Rosa-sinensis** (1.00) | **unhealthy** (0.9898) | *Diagnosis Unavailable* | SEVERE (1.000) | **Unhealthy Rosa-sinensis Leaf (Severe)** |

---

## 5. Remaining Limitations

- **Desiccated Leaf Gate Recall**: Desiccated/curled leaves exhibit altered Hu shape moments, yielding lower Phase 1 confidence scores (`0.16 - 0.21`) than flat green leaves.
- **Nutrient Diagnosis Availability**: Phase 3 remains in `"Nutrient diagnosis unavailable — validated nutrient-labelled data is required."` state until physical laboratory-labelled experimental leaf samples are collected in `dataset/nutrient_development/`.
