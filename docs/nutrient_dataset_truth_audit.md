# Rosa-sinensis Nutrient Dataset Truth Audit & Scientific Policy

This document presents the formal scientific audit of nutrient metadata, simulated generation code, physical image availability, and ground-truth validity for the *Rosa-sinensis* nutrient-deficiency detection research phase.

---

## 🚨 CRITICAL SCIENTIFIC POLICY & CORRECTION

> [!CAUTION]
> **SYNTHETIC & RANDOMLY GENERATED NUTRIENT GROUND TRUTH IS STRICTLY PROHIBITED.**
> Any code or metadata using `random.choice()` or `random.uniform()` to generate nutrient conditions, concentrations ($\% \text{N}$, $\% \text{P}$, $\% \text{K}$, $\text{ppm Fe}$), or ground-truth verification methods (e.g. simulating ICP-OES measurements) represents **FABRICATED GROUND TRUTH**.
>
> **No machine learning classifier may be trained on simulated or randomly generated nutrient labels.**

---

## 1. Itemized Truth Audit

### A. Schema / Metadata Template
- **Status**: **`VALID & PRESERVED`**
- **Structure**:
  ```csv
  plant_id,leaf_id,image_path,nutrient_condition,treatment_applied,nitrogen_concentration_pct,phosphorus_concentration_pct,potassium_concentration_pct,iron_concentration_ppm,ground_truth_method
  ```
- **Usage**: Kept strictly as a reference metadata template ([dataset/nutrient_development/metadata_template.csv](file:///c:/Users/DELL/Downloads/Leaf_vein-main/Leaf_vein-main/dataset/nutrient_development/metadata_template.csv)).

### B. Actual Physical Image Data
- **Status**: **`0 IMAGES PRESENT`**
- **Audit Findings**:
  - `dataset/nutrient_development/healthy/`: 0 images
  - `dataset/nutrient_development/nitrogen_deficient/`: 0 images
  - `dataset/nutrient_development/phosphorus_deficient/`: 0 images
  - `dataset/nutrient_development/potassium_deficient/`: 0 images
  - `dataset/nutrient_development/iron_deficient/`: 0 images
- **Conclusion**: Zero physical leaf photos currently exist in `dataset/nutrient_development/`.

### C. Actual Experimental Measurements
- **Status**: **`0 MEASUREMENTS PRESENT`**
- **Audit Findings**: Zero physical ICP-OES, Kjeldahl, or hydroponic treatment measurements exist in the dataset.

### D. Simulated / Generated Values
- **Status**: **`INVALID & REJECTED`**
- **Audit Findings**: Any metadata generated using Python pseudo-random functions (`random.choice()`, `random.uniform()`) creates false claims of lab verification (e.g. claiming ICP-OES spectrometry for unmeasured plants).
- **Policy**: All simulated rows are flagged as **FABRICATED DATA** and rejected from training.

### E. Scientifically Valid Ground Truth Requirements
- **Tier 1 (Hydroponic Treatment)**: Plants grown under controlled nutrient-withholding solutions ($-\text{N}$, $-\text{P}$, $-\text{K}$, $-\text{Fe}$).
- **Tier 2 (Laboratory Spectrometry)**: ICP-OES/ICP-MS elemental tissue analysis.
- **Tier 3 (Soil Testing)**: Documented substrate analysis + single-nutrient fertilization.

### F. Invalid / Fabricated Ground Truth Categories
- Randomly generated Python metadata.
- Unconfirmed visual guesses or re-labeled visual condition images (`pale` or `dried`).
- Synthetic image generation algorithms.

---

## 2. Non-Mutation & Non-Interference Verification

- **`dataset/train/`**: **0 modified** (Preserved intact)
- **`dataset/val/`**: **0 modified** (Preserved intact)
- **`dataset/test/`**: **0 modified** (Preserved intact)
- **`dataset/real_world_test/`**: **0 modified** (Preserved intact)
- **Stage 1 Identifier (`hibiscus_classifier.pkl`)**: **Frozen**
- **Stage 2 Feature Classifier (`best_health_feature_model.pkl`)**: **Frozen**
- **Stage 2 MobileNetV2 Models (`best_health_model.pth` & `augmented.pth`)**: **Frozen**
- **Nutrient Classifier Training**: **0 models trained** (Strictly stopped before training)

---

## 3. Final Scientific Decision

### **"NOT VALID FOR NUTRIENT MODEL TRAINING"**

### Rationale:
1. Simulated or randomly generated metadata values do not represent real plant biology or laboratory measurements.
2. Zero physical leaf photos currently exist in `dataset/nutrient_development/`.
3. Training a nutrient-deficiency model on synthetic ground truth is scientifically invalid.

---

## 4. Recommended 3-Class Research Experiment Strategy

To avoid requiring all five nutrient deficiency classes immediately, the research pipeline can be incrementally deployed as a **3-Class Experiment** as soon as reliable data is collected:

```text
3-Class Initial Experiment:
  1. Healthy (Control)
  2. Nitrogen Deficient (-N)
  3. Iron Deficient (-Fe)

Future Expansion (5-Class):
  4. Phosphorus Deficient (-P)
  5. Potassium Deficient (-K)
```

Once real physical leaf photos and real laboratory measurements are obtained, the feature pipeline can finally execute:

$$\text{Leaf Image} \longrightarrow \text{Segmentation} \longrightarrow \text{Colour/Chlorosis} \longrightarrow \text{Vein Density/Thickness/Distribution} \longrightarrow \text{Feature Vector} \longrightarrow \text{N/P/K/Fe Classifier}$$
