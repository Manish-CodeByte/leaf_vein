import cv2
import numpy as np
from skimage.morphology import skeletonize

def extract_vein_architecture_features(gray_leaf, leaf_mask):
    """
    Extracts leaf vein architecture features:
    1. Vein Density (vein centerline length / leaf area)
    2. Vein Thickness (mean, median, std via Euclidean Distance Transform)
    3. Vein Spatial Distribution (central vs peripheral quadrant densities and ratio)
    
    Parameters:
        gray_leaf (ndarray): Grayscale cropped leaf ROI.
        leaf_mask (ndarray): 0/255 binary silhouette mask of the leaf.
        
    Returns:
        dict: Vein architecture feature dictionary.
    """
    if gray_leaf is None or leaf_mask is None or np.sum(leaf_mask > 0) == 0:
        return {
            "vein_density": 0.0,
            "vein_thickness_mean": 0.0,
            "vein_thickness_median": 0.0,
            "vein_thickness_std": 0.0,
            "central_vein_density": 0.0,
            "peripheral_vein_density": 0.0,
            "central_peripheral_density_ratio": 0.0
        }

    # 1. Vein Mask Extraction (High-Pass Gaussian Filter)
    blur_large = cv2.GaussianBlur(gray_leaf, (31, 31), 0)
    vein_diff = cv2.subtract(gray_leaf, blur_large)
    vein_norm = cv2.normalize(vein_diff, None, 0, 255, cv2.NORM_MINMAX)
    
    # Binary vein mask
    _, vein_mask = cv2.threshold(vein_norm, 25, 255, cv2.THRESH_BINARY)
    vein_mask = cv2.bitwise_and(vein_mask, vein_mask, mask=leaf_mask)

    # 1-Pixel Skeletonization
    binary_veins = vein_mask > 0
    skeleton = skeletonize(binary_veins)
    skeleton = (skeleton.astype(np.uint8)) * 255
    skeleton = cv2.bitwise_and(skeleton, skeleton, mask=leaf_mask)

    total_leaf_pixels = float(np.sum(leaf_mask > 0))
    total_vein_skeleton_pixels = float(np.sum(skeleton == 255))

    # --- Feature 1: Vein Density ---
    vein_density = total_vein_skeleton_pixels / total_leaf_pixels if total_leaf_pixels > 0 else 0.0

    # --- Feature 2: Vein Thickness via Euclidean Distance Transform ---
    vein_thickness_mean = 0.0
    vein_thickness_median = 0.0
    vein_thickness_std = 0.0

    vein_pixel_count = np.sum(vein_mask > 0)
    if vein_pixel_count > 0:
        # Distance transform computes distance from each vein pixel to nearest non-vein background pixel
        dist_transform = cv2.distanceTransform(vein_mask, cv2.DIST_L2, 5)
        local_radii = dist_transform[vein_mask > 0]
        local_thicknesses = local_radii * 2.0  # Thickness = 2 * local radius
        
        if len(local_thicknesses) > 0:
            vein_thickness_mean = float(np.mean(local_thicknesses))
            vein_thickness_median = float(np.median(local_thicknesses))
            vein_thickness_std = float(np.std(local_thicknesses))

    # --- Feature 3: Vein Spatial Distribution (Central vs Peripheral Leaf Zones) ---
    # Define Central Region by eroding the leaf mask by ~25% of kernel size
    kernel_size = max(5, int(min(leaf_mask.shape) * 0.15))
    if kernel_size % 2 == 0:
        kernel_size += 1
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    central_mask = cv2.erode(leaf_mask, erode_kernel, iterations=1)
    peripheral_mask = cv2.subtract(leaf_mask, central_mask)

    central_leaf_pixels = float(np.sum(central_mask > 0))
    peripheral_leaf_pixels = float(np.sum(peripheral_mask > 0))

    central_skeleton_pixels = float(np.sum(cv2.bitwise_and(skeleton, skeleton, mask=central_mask) == 255))
    peripheral_skeleton_pixels = float(np.sum(cv2.bitwise_and(skeleton, skeleton, mask=peripheral_mask) == 255))

    central_vein_density = central_skeleton_pixels / central_leaf_pixels if central_leaf_pixels > 0 else 0.0
    peripheral_vein_density = peripheral_skeleton_pixels / peripheral_leaf_pixels if peripheral_leaf_pixels > 0 else 0.0

    if peripheral_vein_density > 0:
        central_peripheral_density_ratio = central_vein_density / peripheral_vein_density
    else:
        central_peripheral_density_ratio = 0.0

    return {
        "vein_density": float(vein_density),
        "vein_thickness_mean": float(vein_thickness_mean),
        "vein_thickness_median": float(vein_thickness_median),
        "vein_thickness_std": float(vein_thickness_std),
        "central_vein_density": float(central_vein_density),
        "peripheral_vein_density": float(peripheral_vein_density),
        "central_peripheral_density_ratio": float(central_peripheral_density_ratio),
        # Helper masks for visualization
        "_vein_mask": vein_mask,
        "_skeleton": skeleton,
        "_central_mask": central_mask,
        "_peripheral_mask": peripheral_mask
    }
