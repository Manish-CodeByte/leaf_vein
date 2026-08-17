import os
import sys
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(BASE_DIR)

from ImagePreprocessing.preprocessing import preprocess_image
from Identification.Features.shape_analysis import extract_shape_features
from Identification.Features.colour_analysis import extract_colour_features
from Identification.Features.texture_analysis import extract_texture_features
from Identification.Features.vein_architecture import extract_vein_architecture_features
from Identification.Features.health_feature_extractor import extract_discoloration_features

def extract_all_nutrient_features(image_path):
    """
    Extracts comprehensive 47-dimensional feature vector for nutrient stress research:
    - Shape (8)
    - Colour (18)
    - LBP Texture (10)
    - Vein Architecture (7)
    - Discoloration & Chlorosis (4)
    
    Returns:
        grouped_dict (dict): Categorized feature dictionary.
        feature_vector (ndarray): 47-dim numeric vector.
        feature_names (list): List of feature names.
    """
    res = preprocess_image(image_path, save_outputs=False)
    if res is None or not res.get("success", False):
        print(f"[-] Preprocessing failed for {image_path}")
        return None, None, None

    preprocessed = res["preprocessed"]
    binary_mask = res["binary_mask"]
    gray_leaf = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY)
    
    # 1. Shape features (8)
    shape_dict = extract_shape_features(preprocessed)
    if shape_dict is None:
        shape_dict = {
            "shape_aspect_ratio": 0.0, "shape_circularity": 0.0, "shape_solidity": 0.0,
            "shape_extent": 0.0, "shape_eccentricity": 0.0,
            "shape_hu_1": 0.0, "shape_hu_2": 0.0, "shape_hu_3": 0.0
        }
        
    # 2. Colour features (18)
    colour_dict = extract_colour_features(preprocessed)
    
    # 3. Texture features (10)
    texture_dict = extract_texture_features(preprocessed)
    
    # 4. Vein Architecture features (7)
    vein_arch_full = extract_vein_architecture_features(gray_leaf, binary_mask)
    vein_dict = {
        "vein_density": vein_arch_full["vein_density"],
        "vein_thickness_mean": vein_arch_full["vein_thickness_mean"],
        "vein_thickness_median": vein_arch_full["vein_thickness_median"],
        "vein_thickness_std": vein_arch_full["vein_thickness_std"],
        "central_vein_density": vein_arch_full["central_vein_density"],
        "peripheral_vein_density": vein_arch_full["peripheral_vein_density"],
        "central_peripheral_density_ratio": vein_arch_full["central_peripheral_density_ratio"]
    }
    
    # 5. Discoloration & Chlorosis features (4)
    discoloration_dict = extract_discoloration_features(preprocessed)
    
    grouped_dict = {
        "shape": shape_dict,
        "colour": colour_dict,
        "texture": texture_dict,
        "vein": vein_dict,
        "discoloration": discoloration_dict
    }
    
    feature_names = []
    vector_values = []
    
    for grp_name, grp_features in [
        ("shape", shape_dict),
        ("color", colour_dict),
        ("texture", texture_dict),
        ("vein", vein_dict),
        ("discoloration", discoloration_dict)
    ]:
        for k, v in grp_features.items():
            fname = k if k.startswith(grp_name) else f"{grp_name}_{k}"
            feature_names.append(fname)
            vector_values.append(float(v))
            
    vector = np.array(vector_values, dtype=np.float32)
    return grouped_dict, vector, feature_names
