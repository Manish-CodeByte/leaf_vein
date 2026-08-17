# Rosa-sinensis Leaf Nutrient Data Collection Protocol

This guide defines the standardized methodology for collecting, photographing, and documenting experimental *Rosa-sinensis* (Hibiscus) leaf samples for nutrient-deficiency research.

---

## 1. Naming Conventions

### A. Plant IDs (`plant_id`)
- Every physical plant must have a unique identifier specifying its treatment group:
  - Control Healthy Plants: `PLANT_CTRL_001`, `PLANT_CTRL_002`, ...
  - Nitrogen Deficient Plants: `PLANT_N_001`, `PLANT_N_002`, ...
  - Phosphorus Deficient Plants: `PLANT_P_001`, `PLANT_P_002`, ...
  - Potassium Deficient Plants: `PLANT_K_001`, `PLANT_K_002`, ...
  - Iron Deficient Plants: `PLANT_FE_001`, `PLANT_FE_002`, ...

### B. Leaf IDs (`leaf_id`)
- Every leaf sampled from a plant must specify its position/order:
  - `LEAF_01`, `LEAF_02`, `LEAF_03`, ...
- Image Filename Format: `<plant_id>_<leaf_id>.jpg` (e.g. `PLANT_N_001_LEAF_02.jpg`).

---

## 2. Photography Protocol & Standardization

To ensure high-quality leaf segmentation and vein extraction:
1. **Background**: Place the detached leaf flat on a solid matte grey or white non-reflective background.
2. **Lighting**: Use diffuse, indirect natural light or dual LED ring lights to avoid harsh specular highlights on the leaf surface.
3. **Camera Angle & Distance**: Position camera directly perpendicular ($90^\circ$ top-down view) to the adaxial (upper) leaf surface.
4. **Orientation**: Align the leaf stem (petiole) pointing downwards.
5. **Resolution**: Minimum $1024 \times 1024$ pixels. Ensure the full leaf contour and primary/secondary vein networks are clearly in focus.

---

## 3. Required Sample Counts & Independent Plant Principle

### A. Target Sample Size
- **Minimum**: **10 to 15 independent physical plants per class**.
- **Target**: 5 to 8 leaves per plant $\rightarrow$ **75 to 120 total leaves per class**.

### B. Why Multiple Leaves from One Plant are NOT Independent
> [!IMPORTANT]
> Multiple leaves harvested from the **same physical plant** share identical genetic background, soil microbiome, potting substrate, micro-climate, and overall health status.
> - Treating leaves from the same plant as independent samples causes **severe plant-level data leakage** if split across training and test sets.
> - Machine learning models will memorize plant-specific leaf textures rather than learning true nutrient deficiency features.
> - **Rule**: The dataset split MUST be grouped by `plant_id` using `data/split_nutrient_dataset.py`.

---

## 4. Nutrient Treatment Recording & Ground-Truth Hierarchy

Document treatment details in `metadata.csv`:

| Field | Example Values | Description |
|---|---|---|
| `treatment` | `Zero_Nitrogen_Hoagland`, `Control_Full_Hoagland` | Exact nutrient solution or soil regime |
| `nutrient_concentration` | `0mM_N`, `0mM_P`, `0.5mM_K` | Quantitative chemical concentration |
| `ground_truth_method` | `controlled_hydroponic`, `icp_lab_verified` | Verification source tier |

### Ground-Truth Tiers:
- **HIGH**: Controlled hydroponic solution withholding or ICP laboratory dry-tissue analysis.
- **MEDIUM**: Documented soil/fertilizer treatment regime.
- **LOW**: Expert visual assessment only (must be explicitly flagged; cannot be upgraded).
- **INVALID**: Unknown or assumed label (prohibited from model training).

---

## 5. Folder Placement Rules

Place image files into their corresponding class folder inside `dataset/nutrient_development/`:

```text
dataset/nutrient_development/
  ├── healthy/
  │     ├── PLANT_CTRL_001_LEAF_01.jpg
  │     └── PLANT_CTRL_001_LEAF_02.jpg
  ├── nitrogen_deficient/
  │     ├── PLANT_N_001_LEAF_01.jpg
  │     └── PLANT_N_001_LEAF_02.jpg
  ├── phosphorus_deficient/
  │     ├── PLANT_P_001_LEAF_01.jpg
  │     └── PLANT_P_001_LEAF_02.jpg
  ├── potassium_deficient/
  │     ├── PLANT_K_001_LEAF_01.jpg
  │     └── PLANT_K_001_LEAF_02.jpg
  └── iron_deficient/
        ├── PLANT_FE_001_LEAF_01.jpg
        └── PLANT_FE_001_LEAF_02.jpg
```
