import os
import sys
import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(BASE_DIR)

from ImagePreprocessing.preprocessing import preprocess_image
from Identification.Features.shape_analysis import extract_shape_features
from Identification.Features.colour_analysis import extract_colour_features
from Identification.Features.texture_analysis import extract_texture_features
from Identification.Features.vein_architecture import extract_vein_architecture_features

def extract_discoloration_features(preprocessed_image):
    """
    Extracts leaf surface discoloration area ratios using mutually exclusive color masks:
    - green_area_ratio (healthy chlorophyll area)
    - yellow_area_ratio (chlorotic area)
    - brown_area_ratio (necrotic/desiccated brown area)
    - discoloration_ratio (union of yellow and brown discolored areas, guaranteed <= 1.0)
    """
    if preprocessed_image is None:
        return {
            "green_area_ratio": 0.0,
            "yellow_area_ratio": 0.0,
            "brown_area_ratio": 0.0,
            "discoloration_ratio": 0.0
        }

    gray = cv2.cvtColor(preprocessed_image, cv2.COLOR_BGR2GRAY)
    leaf_mask = (gray > 10).astype(np.uint8) * 255
    total_leaf_pixels = float(np.sum(leaf_mask > 0))

    if total_leaf_pixels == 0:
        return {
            "green_area_ratio": 0.0,
            "yellow_area_ratio": 0.0,
            "brown_area_ratio": 0.0,
            "discoloration_ratio": 0.0
        }

    hsv = cv2.cvtColor(preprocessed_image, cv2.COLOR_BGR2HSV)
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    is_leaf = leaf_mask > 0

    # Define mutually exclusive color criteria to prevent overlapping pixel counts
    is_green = is_leaf & (H >= 25) & (H <= 95) & (S >= 30) & (V >= 30)
    is_yellow = is_leaf & (H >= 12) & (H < 25) & (S >= 30) & (V >= 70) & (~is_green)
    is_brown = is_leaf & (
        ((H < 12) & (S >= 20) & (V >= 20)) |
        ((H >= 12) & (H < 25) & (S >= 20) & (V < 70))
    ) & (~is_green) & (~is_yellow)

    green_pixels = float(np.sum(is_green))
    yellow_pixels = float(np.sum(is_yellow))
    brown_pixels = float(np.sum(is_brown))
    discolor_pixels = float(np.sum(is_yellow | is_brown))

    green_area_ratio = green_pixels / total_leaf_pixels
    yellow_area_ratio = yellow_pixels / total_leaf_pixels
    brown_area_ratio = brown_pixels / total_leaf_pixels
    discoloration_ratio = discolor_pixels / total_leaf_pixels

    return {
        "green_area_ratio": float(green_area_ratio),
        "yellow_area_ratio": float(yellow_area_ratio),
        "brown_area_ratio": float(brown_area_ratio),
        "discoloration_ratio": float(discoloration_ratio)
    }

def extract_all_health_features(image_path):
    """
    Extracts the complete Stage 2 Botanical Health Feature Vector for a leaf image:
    Groups:
    1. SHAPE (8 features)
    2. COLOUR (18 features)
    3. TEXTURE (10 features)
    4. VEIN ARCHITECTURE (7 features)
    5. DISCOLORATION (4 features)
    
    Total Feature Vector Length: 47 Features.
    Returns:
        feature_dict (dict): Grouped dictionary of features.
        vector (ndarray): 1D float64 NumPy array of feature values.
        feature_names (list): List of feature names matching the vector indices.
    """
    res = preprocess_image(image_path, save_outputs=False)
    if res is None or not res.get("success", False):
        print(f"[-] Preprocessing failed for {image_path}")
        return None, None, None

    preprocessed = res["preprocessed"]
    binary_mask = res["binary_mask"]

    gray_leaf = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY)

    # 1. Shape Features (8)
    shape_feats = extract_shape_features(preprocessed)
    if shape_feats is None:
        # Fallback default shape dictionary if contour is minimal
        shape_feats = {
            "shape_aspect_ratio": 0.0, "shape_circularity": 0.0, "shape_solidity": 0.0,
            "shape_extent": 0.0, "shape_eccentricity": 0.0,
            "shape_hu_1": 0.0, "shape_hu_2": 0.0, "shape_hu_3": 0.0
        }

    # 2. Colour Features (18)
    color_feats = extract_colour_features(preprocessed)

    # 3. Texture Features (10)
    texture_feats = extract_texture_features(preprocessed)

    # 4. Vein Architecture Features (7)
    vein_arch_full = extract_vein_architecture_features(gray_leaf, binary_mask)
    vein_feats = {
        "vein_density": vein_arch_full["vein_density"],
        "vein_thickness_mean": vein_arch_full["vein_thickness_mean"],
        "vein_thickness_median": vein_arch_full["vein_thickness_median"],
        "vein_thickness_std": vein_arch_full["vein_thickness_std"],
        "central_vein_density": vein_arch_full["central_vein_density"],
        "peripheral_vein_density": vein_arch_full["peripheral_vein_density"],
        "central_peripheral_density_ratio": vein_arch_full["central_peripheral_density_ratio"]
    }

    # 5. Discoloration Features (4)
    discolor_feats = extract_discoloration_features(preprocessed)

    grouped_dict = {
        "shape": shape_feats,
        "colour": color_feats,
        "texture": texture_feats,
        "vein": vein_feats,
        "discoloration": discolor_feats,
        "_internal_res": res,
        "_internal_vein_arch": vein_arch_full
    }

    # Construct clean ordered feature vector
    flat_dict = {}
    flat_dict.update(shape_feats)
    flat_dict.update(color_feats)
    flat_dict.update(texture_feats)
    flat_dict.update(vein_feats)
    flat_dict.update(discolor_feats)

    feature_names = sorted(flat_dict.keys())
    vector = np.array([flat_dict[fn] for fn in feature_names], dtype=np.float64)

    return grouped_dict, vector, feature_names
