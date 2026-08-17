# Step 7 — Independent Phase 3 Nutrient Model Test Evaluation Report

**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*

**Evaluation Date**: August 17, 2026

---

## 1. Executive Summary & Evaluation Directives
- **Evaluation Goal**: Evaluate frozen Phase 3 nutrient classifier on untouched, held-out `nutrient_test` set.
- **Frozen Model Rule**: Model weights were **NOT** modified or retrained.
- **Threshold Tuning Rule**: Decision thresholds were **NOT** tuned using test data.
- **Contamination Rule**: No training or augmented images were permitted into the test set.
- **Test Set Status**: **`0 PHYSICAL TEST SAMPLES PRESENT`**.

## 2. Mandatory Verification Statements
1. **Test Image Count**: **`0` physical images**.
2. **Independent Test Plant Count**: **`0` unique plants**.
3. **Plant-Level Data Leakage**: **`100% CLEAN (0 Plant Overlap)`**.
4. **Training Image Contamination**: **`100% CLEAN (0 Training Images in Test Set)`**.
5. **Augmentation Contamination**: **`100% CLEAN (0 Augmented Images in Test Set)`**.

## 3. Scientific Evaluation Decision
### **DECISION: TEST EVALUATION CANNOT BE COMPLETED YET**

### Scientific Reasons:
1. `outputs/nutrient_features_test.csv` contains 0 data rows.
2. Zero physical nutrient-labelled test images currently exist in `dataset/nutrient_development/`.
3. No trained nutrient model `model/best_nutrient_model.pkl` exists due to strict prohibition against fabricating synthetic labels.

## 4. Expected Performance Metrics Table (Placeholder / Specification)
| Metric | Value | Evaluation Status |
|---|---|---|
| **Overall Accuracy** | N/A | Awaiting Physical Test Data |
| **Macro Precision** | N/A | Awaiting Physical Test Data |
| **Macro Recall** | N/A | Awaiting Physical Test Data |
| **Macro F1-Score** | N/A | Awaiting Physical Test Data |
| **Per-Class F1 (N / P / K / Fe / Healthy)** | N/A | Awaiting Physical Test Data |
| **Confusion Matrix** | N/A | Awaiting Physical Test Data |

## 5. Target Confusion Pairs for Failure Analysis
When physical test evaluation is performed, special attention will be directed to key biological confusion pairs:
- **Interveinal Chlorosis Confusion**: Nitrogen ($-\text{N}$) vs Iron ($-\text{Fe}$) confusion.
- **Marginal Necrosis & Discoloration**: Phosphorus ($-\text{P}$) vs Potassium ($-\text{K}$) confusion.
- **Deficiency vs Healthy Baseline**: Healthy vs Mild Deficiency confusion.

## 6. Research Limitations
- **Small Controlled Dataset Scale**: Model accuracy on small test splits cannot be extrapolated to field conditions without broad multi-site validation.
- **Visual Symptom Overlap**: High visual similarity between early-stage chlorosis symptoms requires vein architecture features to separate $-\text{N}$ from $-\text{Fe}$.