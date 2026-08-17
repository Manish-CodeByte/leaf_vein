# Rosa-sinensis Nutrient Stress Detection Research Plan

This document outlines the formal research hypothesis, feature engineering design, model ablation framework, and evaluation methodology for early detection of nutrient stress in *Rosa-sinensis* using leaf vein architecture and colour features.

---

## 1. Research Question & Hypothesis

### Research Question
*"Can leaf vein architecture (density, EDT thickness, spatial distribution, skeleton branching) combined with colour, texture, and shape features improve early classification of nutrient stress in Rosa-sinensis leaves compared to colour and texture features alone?"*

### Research Hypothesis
*"Specific nutrient deficiencies alter leaf vascular transport, structural cell wall thickness, and chlorophyll distribution patterns. Combining engineered leaf-vein architectural features with colour, surface discoloration, and texture metrics will allow machine-learning classifiers to detect subtle early nutrient stress before macro-structural leaf death occurs."*

> [!NOTE]
> This hypothesis is an unproven research proposition to be empirically tested against controlled laboratory data. It must **NOT** be stated as a proven fact prior to experimental evaluation.

---

## 2. Feature Vector Design

The proposed feature pipeline extracts a comprehensive vector across five distinct feature domains:

1. **Colour Features (18 dimensions)**:
   - RGB mean & std (6)
   - HSV mean & std (6)
   - LAB mean & std (6)
2. **Surface Discoloration & Chlorosis (4 dimensions)**:
   - Green area ratio ($0.0 \le r \le 1.0$)
   - Yellow area ratio ($0.0 \le r \le 1.0$)
   - Brown area ratio ($0.0 \le r \le 1.0$)
   - Chlorosis / Discoloration ratio (Union of non-green leaf area, $0.0 \le r \le 1.0$)
3. **Texture Features (10 dimensions)**:
   - Local Binary Patterns (`LBP`) 10-bin normalized histogram
4. **Shape Features (8 dimensions)**:
   - Aspect ratio, circularity, solidity, extent, eccentricity, Hu invariant moments 1–3
5. **Vein Architecture Features (7+ dimensions)**:
   - Vein density ($\text{vein\_pixels} / \text{leaf\_area}$)
   - Euclidean Distance Transform (EDT) vein thickness (mean, median, std)
   - Central vs. peripheral quadrant spatial vein ratio
   - Skeleton junction / branching node count density

---

## 3. Experimental Ablation Framework

To evaluate whether leaf vein architecture provides measurable value, models will be trained and evaluated across four controlled feature subsets:

| Configuration | Feature Set | Included Features | Primary Question Tested |
|---|---|---|---|
| **Model A** | **Colour + Texture** | Colour (18) + Discoloration (4) + Texture (10) | Baseline surface visual appearance |
| **Model B** | **Colour + Texture + Shape** | Model A + Shape (8) | Impact of 2D leaf silhouette |
| **Model C** | **Colour + Texture + Vein** | Model A + Vein Architecture (7) | **Impact of vascular vein architecture** |
| **Model D** | **Full Feature Set** | All features (Shape + Colour + Texture + Vein + Discoloration) | Combined multi-modal feature vector |

### Machine Learning Baseline Algorithms
- **Baseline 1**: Logistic Regression (L2 regularization, balanced weights)
- **Baseline 2**: Random Forest Classifier (100 trees, max depth 5)
- **Baseline 3**: Support Vector Machine (RBF Kernel, C=1.0)

---

## 4. Evaluation Methodology & Scientific Metrics

Models will be evaluated on an isolated plant-level test set using:
- **Macro Precision, Recall, and F1-Score**
- **Per-Class F1-Score** (`healthy`, `nitrogen_deficient`, `phosphorus_deficient`, `potassium_deficient`, `iron_deficient`)
- **Confusion Matrix Analysis**

### Key Scientific Evaluation Question
> **"Do vein architectural features produce a statistically significant and reproducible improvement in nutrient stress classification accuracy over colour and texture alone?"**

If vein features do **NOT** yield a measurable improvement, that finding will be reported honestly as a valid scientific result.
