# Rosa-sinensis Nutrient Deficiency Ground Truth Protocol

This document defines the scientific ground truth requirements and labeling hierarchy for research on early detection of nutrient stress in *Rosa-sinensis* (Hibiscus) using leaf vein architecture and colour features.

---

## 1. Core Scientific Rule

> [!IMPORTANT]
> Visual symptoms alone (e.g. leaf yellowing or drying) **MUST NOT** be assumed to represent specific nutrient deficiencies without explicit ground-truth verification.
> - **Yellowing (Chlorosis)**: Can stem from Nitrogen deficiency, Iron chlorosis, Magnesium deficiency, root rot, or over-watering.
> - **Browning / Desiccation (Necrosis)**: Can stem from Potassium deficiency, drought stress, salt burn, or heat desiccation.

Visual condition categories (`healthy`, `pale`, `dried`) must **NEVER** be arbitrarily renamed to nutrient deficiencies (`nitrogen_deficient`, `potassium_deficient`).

---

## 2. Ground Truth Labeling Hierarchy

To maintain rigorous scientific validity, nutrient deficiency labels assigned to images in `dataset/nutrient_development/` must specify their verification source using the following hierarchy:

| Level | Ground-Truth Method | Confidence Tier | Description |
|---|---|---|---|
| **Tier 1** | **Controlled Nutrient-Treatment Experiment** | **Highest (Gold Standard)** | Plants grown in hydroponic/sand culture under controlled Hoagland solution treatments withholding specific single nutrients ($-\text{N}$, $-\text{P}$, $-\text{K}$, $-\text{Fe}$). |
| **Tier 2** | **Foliar / Plant Tissue Chemical Analysis** | **High (Laboratory Verified)** | Inductively Coupled Plasma (ICP-OES/ICP-MS) or Kjeldahl laboratory analysis measuring dry leaf tissue elemental concentrations ($\% \text{N}$, $\% \text{P}$, $\% \text{K}$, $\text{ppm Fe}$). |
| **Tier 3** | **Soil & Substrate Chemical Analysis** | **Medium-High** | Soil testing combined with documented single-nutrient fertilizer application and clinical deficiency reversal. |
| **Tier 4** | **Expert Agronomic Visual Diagnosis** | **Medium-Low (Lower Confidence)** | Diagnosis performed by certified plant pathologists or horticulturists observing progressive spatial symptoms across leaf nodes. Must be explicitly flagged as `visual_expert` in `metadata.csv`. |
| **Tier 5** | **Unverified / Web Sourced** | **Invalid (Prohibited)** | Random web images or unconfirmed visual guesses. **STRICTLY PROHIBITED**. |

---

## 3. Required Metadata Fields (`dataset/nutrient_development/metadata.csv`)

Every image added to `dataset/nutrient_development/` must include a corresponding row in `metadata.csv`:

```csv
image_path,plant_id,leaf_id,nutrient_condition,treatment,nutrient_concentration,date,leaf_age,leaf_position,source,ground_truth_method
```

- `plant_id`: Unique identifier for the individual physical plant (e.g. `PLANT_N_001`). Essential for preventing plant-level data leakage across train/val/test splits.
- `leaf_id`: Unique identifier for the specific leaf on the plant.
- `nutrient_condition`: Target class (`healthy`, `nitrogen_deficient`, `phosphorus_deficient`, `potassium_deficient`, `iron_deficient`).
- `treatment`: Specific solution or treatment applied (e.g. `0mM_N_Hoagland`, `Control_Full_Nutrient`).
- `ground_truth_method`: One of `controlled_hydroponic`, `icp_lab_verified`, `soil_test`, `visual_expert`.
