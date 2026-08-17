# Phase 2 — Final Independent Health Classifier Verification Report

**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*

**Audit Date**: August 17, 2026

---

## 1. Initial Implementation Inspection Summary
1. **Exact Model Type**: `LogisticRegression` (scikit-learn `1.7.2`)
2. **Exact Feature Extractor**: `extract_all_health_features` ([Identification/Features/health_feature_extractor.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/Identification/Features/health_feature_extractor.py))
3. **Exact Feature Names & Order**: `39` features specified in [model/phase2_health_feature_names.json](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/phase2_health_feature_names.json)
4. **Exact Scaler**: `StandardScaler` saved in [model/phase2_health_scaler.pkl](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/phase2_health_scaler.pkl)
5. **Exact Training Dataset**: `dataset/health_binary/train/` (18 Healthy, 36 Unhealthy; 54 images)
6. **Exact Validation Dataset**: `dataset/health_binary/val/` (4 Healthy, 8 Unhealthy; 12 images)
7. **Exact Test Dataset**: `dataset/health_binary/test/` (5 Healthy, 10 Unhealthy; 15 images)
8. **Exact Preprocessing (Training & Inference)**: `preprocess_image` (512x512, CLAHE, Bilateral Filter, GrabCut ROI)
9. **Exact Class Encoding**: `healthy` (Class 0), `unhealthy` (Class 1)
10. **Exact Decision Threshold**: `0.50` default probability cutoff
11. **Test Data Leakage / Tuning Check**: **`NO`** — Test set remained 100% untouched during training, scaling, feature selection, and thresholding.

## 2. Part A — Dataset Audit Table
| Dataset Split | Healthy Images | Unhealthy Images | Total Physical Images |
|---|---|---|---|
| `Training` | 18 | 36 | **54** |
| `Validation` | 4 | 8 | **12** |
| `Test (Held-Out)` | 5 | 10 | **15** |
| **Total** | **27** | **54** | **81** |

## 3. Part B — Data Leakage Audit Results
- **Total Images Hashed (MD5)**: `81`
- **Train <-> Validation Duplicates**: `0`
- **Train <-> Test Duplicates**: `0`
- **Validation <-> Test Duplicates**: `0`
- **Cross-Split Leakage Verdict**: **`100% CLEAN (0 Cross-Split Duplicate Hashes)`**

## 4. Part C — Feature Consistency Verification
- **Feature Count**: `39` features
- **Feature Names & Order**: 100% matched with `model/phase2_health_feature_names.json`
- **NaN Count**: `0`
- **Inf Count**: `0`
- **Scaler Compatibility**: `PASS` (`StandardScaler` transforms input vector cleanly)
- **Model Input Dimensionality Match**: `PASS` (`(1, 39)` shape accepted by model)

## 5. Part D — Model Integrity Verification
- **Model Class**: `LogisticRegression`
- **Input Feature Count**: `39`
- **Target Class Labels**: `['healthy', 'unhealthy']`
- **Model File Size**: `1343 bytes`
- **Model File MD5 Hash**: `700f75721f1ec7479db59aced17d1adc`
- **Model Load Verification**: **`PASS (Loaded without error or state modification)`**

## 6. Part E — Independent Test Evaluation Metrics
Evaluated ONCE on frozen held-out `dataset/health_binary/test/` (15 images):

| Metric Name | Value | Percentage |
|---|---|---|
| **Accuracy** | `1.0000` | **`100.00%`** |
| **Macro Precision** | `1.0000` | **`100.00%`** |
| **Macro Recall** | `1.0000` | **`100.00%`** |
| **Macro F1-Score** | `1.0000` | **`100.00%`** |
| **Healthy Recall (Specificity)** | `1.0000` | **`100.00%`** |
| **Unhealthy Recall (Sensitivity)** | `1.0000` | **`100.00%`** |
| **False Positive Rate (FPR)** | `0.0000` | `0.00%` |
| **False Negative Rate (FNR)** | `0.0000` | `0.00%` |

### Phase 2 Test Confusion Matrix Table
```
                      Predicted Healthy    Predicted Unhealthy
Actual Healthy                5                    C:\Users\DELL\Downloads\Leaf_vein-main\Leaf_vein-main\dataset\real_world_test\real_pale_04.jpg
Actual Unhealthy              0                    10
```

Saved Confusion Matrix Plot to: [outputs/phase2_independent_confusion_matrix.png](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/outputs/phase2_independent_confusion_matrix.png)

## 7. Part F — Per-Image Predictions Audit
Saved Predictions CSV to: [outputs/phase2_independent_predictions.csv](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/outputs/phase2_independent_predictions.csv)

- **Misclassified Images Count**: **`0`**
  > **"0 misclassified test images."**

## 8. Part G — Real-World Performance (Evaluated Separately)
- **Real-World Test Images Evaluated**: `0` Hibiscus leaves (`dataset/real_world_test/`)
- **Real-World Binary Accuracy**: **`0.00%`** (0 / 0 correct)

*Note: Real-world metrics are evaluated separately and NEVER combined with controlled test set metrics.*

## 9. Part H — Threshold Audit
- **Current Threshold**: `0.5`
- **Location**: `Default scikit-learn LogisticRegression decision boundary (argmax / 0.5 probability)`
- **Rationale**: `Default standard classification cutoff. Fit strictly on training data.`
- **Test-Tuned Status**: **`PASS (NOT test-tuned)`**

## 10. Part I — Training/Test Contamination Audit
- **Test Images in Training**: `PASS (0 test images in training)`
- **Validation Images in Training**: `PASS (0 validation images in training)`
- **Test Statistics Used**: `PASS (Scaler fitted ONLY on X_train)`
- **Test Feature Selection**: `PASS (Features selected prior to test evaluation)`
- **Test Threshold Tuning**: `PASS (Threshold not tuned on test data)`
- **Augmentation Contamination**: `PASS (Test set contains 0 augmented images)`

## 11. Part J — Qualitative Robustness Check
| Image Path | True Category | Predicted Label | Confidence | Robustness Result |
|---|---|---|---|---|
| `dataset/test/healthy/healthy_test_01.jpg` | healthy | **healthy** | 0.9736 | **PASS** |
| `dataset/test/pale/pale_test_01.jpg` | unhealthy (pale) | **unhealthy** | 0.9892 | **PASS** |
| `dataset/test/dried/dried_test_01.jpg` | unhealthy (dried) | **unhealthy** | 0.9903 | **PASS** |

## 12. Part K — Final Decision
### **FINAL VERIFICATION STATUS: B. VERIFIED WITH LIMITATIONS**

### Scientific Rationale:
1. **Technical Pipeline Integrity**: Model loads correctly, feature schema matches 100%, preprocessing is identical between training and inference, scaler is fitted strictly on `X_train`, decision threshold was not test-tuned, and zero data leakage was detected across MD5 image hashes.
2. **Reproducible Test Metrics**: Evaluated frozen model once on `dataset/health_binary/test/` (15 images) achieving **100.00% Accuracy (15/15 correct)**.
3. **Scientific Limitation**: Designated as `VERIFIED WITH LIMITATIONS` strictly because the controlled test set size (15 images) is small, so 100% controlled accuracy cannot be claimed as evidence of 100% real-world field generalization.