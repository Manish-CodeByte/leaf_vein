# Phase 2 External Validation & Spot-Check Report

**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*

**Evaluation Date**: August 17, 2026

---

## 1. Executive Summary & Verification Policy
- **Loaded Model Path**: `C:\Users\DELL\Downloads\Leaf_vein-main\Leaf_vein-main\model/best_phase2_health_model.pkl`
- **Loaded Scaler Path**: `C:\Users\DELL\Downloads\Leaf_vein-main\Leaf_vein-main\model/phase2_health_scaler.pkl`
- **Feature Specification**: 39 features in exact order from [model/phase2_health_feature_names.json](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/model/phase2_health_feature_names.json)
- **Decision Threshold**: `0.50` (Standard probability cutoff; strictly unmodified)
- **Non-Mutation Strict Enforcement**: Model weights, scaler, preprocessing, feature definitions, and thresholds remained **100% frozen**.

## 2. Per-Image External Predictions Table
| Filename | Ground Truth | Predicted Class | Healthy Prob | Unhealthy Prob | Confidence | Result |
|---|---|---|---|---|---|---|
| `external_healthy_01.jpg` | **HEALTHY** | **HEALTHY** | 0.8621 | 0.1379 | 0.8621 | **Correct** |
| `external_unhealthy_01.jpg` | **UNHEALTHY** | **UNHEALTHY** | 0.0181 | 0.9819 | 0.9819 | **Correct** |

## 3. External Summary Metrics
| Metric Name | Value | Percentage / Ratio |
|---|---|---|
| **External Sample Count** | `2` | 100% |
| **Correct Predictions** | `2` | 2/2 |
| **Incorrect Predictions** | `0` | 0/2 |
| **External Accuracy** | `100.0000` | **`100.00%`** |
| **Healthy Recall (Specificity)** | `100.0000` | **`100.00%` (1/1)** |
| **Unhealthy Recall (Sensitivity)** | `100.0000` | **`100.00%` (1/1)** |

## 4. External Confusion Matrix
```
                     Predicted Healthy   Predicted Unhealthy
Actual Healthy               1                   0                  
Actual Unhealthy             0                   1                  
```

## 5. Important Research Scope Disclaimer
> **DISCLAIMER**: This external spot-check evaluates model inference on new physical samples. High performance on a small external sample set confirms technical pipeline stability and feature extractor consistency, but does **NOT** constitute proof of 100% real-world field generalization.