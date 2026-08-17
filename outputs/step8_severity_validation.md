# Step 8 — Severity Classification & Symptom Analyzer Audit Report

**Academic Research Title**: *Early Detection of Rosa-sinensis Plant Health and Nutrient Deficiency using Leaf Colour, Chlorosis and Leaf Vein Architecture*

**Audit Date**: August 17, 2026

---

## 1. Executive Summary & Scientific Policy
- **Biological Ground Truth Rule**: Model confidence MUST NOT be interpreted as biological severity.
- **Scientific Label Requirement**: Output is explicitly designated as **`"VISUAL SEVERITY ESTIMATE"`** (not `"CONFIRMED SEVERITY"`).
- **Model Training Prohibition**: Zero machine learning severity models were trained because no severity-labelled ground truth dataset currently exists.

## 2. Severity Analyzer Formulation & Audit Breakdown
### Formula & Feature Inputs ([Identification/Features/severity_analyzer.py](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/Identification/Features/severity_analyzer.py))
$$\text{Symptom Base} = (r_{\text{yellow}} \times 0.70) + (r_{\text{brown}} \times 1.50) + (r_{\text{affected}} \times 0.30)$$
$$\text{Severity Score } s = \text{clip}(\text{Symptom Base} + \text{Vein Penalty}, 0.0, 1.0)$$

- **Necrosis Weight (1.5x)**: Browning/necrosis is weighted higher due to irreversible cell damage.
- **Vein Structural Penalty**: Added if vein density drops below 0.01 or degrades.
- **Threshold Status**: Manually configured heuristic thresholds (`mild=0.05`, `mod=0.25`, `severe=0.60`). These are expert-guided research prototype thresholds, **NOT learned or clinically validated**.

## 3. Mandatory Verification Checklist
- [x] **Model Confidence Misuse Check**: **`PASS (0% Confidence Input)`** — Severity is calculated purely from visual symptom area ratios, completely independent of classifier prediction confidence.
- [x] **Output Label Designation**: **`PASS`** — Output explicitly reports `severity_label_type: "visual_severity_estimate"`.
- [x] **Nutrient Type Dependency**: **`PASS`** — Symptom severity measures general leaf area damage regardless of deficiency category.
- [x] **Machine Learning Severity Model**: **`PASS`** — No ML severity model was trained without validated ground truth.

## 4. Test Case Validation Table
| Test Case Name | Green Area Ratio | Yellow Chlorosis | Brown Necrosis | Symptom Score | Visual Severity Class | Output Label Type |
|---|---|---|---|---|---|---|
| `Healthy Baseline` | 0.99 | 0.0 | 0.0 | **0.003** | **`HEALTHY`** | `visual_severity_estimate` |
| `Mild Chlorosis` | 0.85 | 0.18 | 0.0 | **0.129** | **`MILD`** | `visual_severity_estimate` |
| `Moderate Deficiency` | 0.55 | 0.55 | 0.05 | **0.455** | **`MODERATE`** | `visual_severity_estimate` |
| `Severe Necrosis` | 0.1 | 0.725 | 0.55 | **1.0** | **`SEVERE`** | `visual_severity_estimate` |

## 5. Research Limitations & Disclosure
- Visual symptom severity represents a physical surface estimate of visible chlorosis/necrosis.
- It does not replace tissue elemental analysis (ICP-OES) for determining physiological deficiency stress levels.