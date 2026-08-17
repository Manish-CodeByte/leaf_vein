# Step 6 — Phase 3 Multiclass Nutrient Classifier Training Report

**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*

**Audit Date**: August 17, 2026

---

## 1. Executive Summary & Training Directives
- **Target Classes**: `healthy`, `nitrogen_deficient`, `phosphorus_deficient`, `potassium_deficient`, `iron_deficient`.
- **Models Specified for Comparison**: Logistic Regression, Random Forest, SVM RBF.
- **Training Dataset Split**: `nutrient_train` (`outputs/nutrient_features_train.csv`).
- **Validation Split**: `nutrient_val` (`outputs/nutrient_features_val.csv`).
- **Held-Out Test Split**: `nutrient_test` (`outputs/nutrient_features_test.csv`).
- **Dataset Status**: **`0 PHYSICAL TRAINING SAMPLES PRESENT`**.

## 2. Scientific Readiness Evaluation
### **DECISION: MODEL TRAINING CANNOT START YET**

### Key Audit Findings:
1. **Training Split (`nutrient_train`)**: Contains **0 data rows**.
2. **Validation Split (`nutrient_val`)**: Contains **0 data rows**.
3. **Test Split (`nutrient_test`)**: Contains **0 data rows**.
4. **Scientific Label Prohibition**: Per explicit research constraints, visual condition labels (`healthy`, `pale`, `dried`) from `dataset/train/` were **NOT** transferred or converted into nutrient deficiency ground truth.
5. **Synthetic Label Prohibition**: Zero synthetic images or random ground-truth labels were generated.

## 3. Dataset Count Summary Table
| Split Name | CSV Path | Physical Samples | Labelled Plants | Readiness Decision |
|---|---|---|---|---|
| `nutrient_train` | `outputs/nutrient_features_train.csv` | 0 | 0 | INSUFFICIENT DATA |
| `nutrient_val` | `outputs/nutrient_features_val.csv` | 0 | 0 | INSUFFICIENT DATA |
| `nutrient_test` | `outputs/nutrient_features_test.csv` | 0 | 0 | INSUFFICIENT DATA |

## 4. Pipeline Integration & Safety Behaviors
- **Untrained Module Behavior**: [predict_unified_pipeline.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/predict_unified_pipeline.py) detects that the Phase 3 nutrient model is not yet trained and returns:
  > `"Nutrient diagnosis unavailable — validated nutrient-labelled data is required."`
- **Phase 1 & Phase 2 Pipeline Integrity**: Phase 1 species gate and Phase 2 binary health classification operate independently and remain **100% operational**.

## 5. Next Steps for Model Training
When physical laboratory-labelled experimental leaf samples (Tier-1 hydroponic or Tier-2 ICP-OES verified) are collected in `dataset/nutrient_development/`:
1. Run `python data/build_nutrient_feature_dataset.py` to extract 47-dimensional feature vectors.
2. Run `python model/train_nutrient_classifier.py` to fit Logistic Regression, Random Forest, and SVM RBF, selecting the optimal model via Validation Macro F1.
3. Evaluate the selected model ONCE on the held-out `nutrient_test` set.