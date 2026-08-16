import os
import cv2
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CLASSES = ["healthy", "pale", "dried"]
SPLITS = {"train": 18, "val": 4, "test": 5} # 18 train, 4 val, 5 test per class (total 27 per class, 81 total)

def create_leaf_canvas(size=(224, 224), health_type="healthy", seed_idx=0):
    """
    Synthesizes a distinct, high-quality botanical leaf image with exact class visual characteristics:
    - healthy: vibrant dark green blade, lighter green veins, serrated leaf margin
    - pale: pale yellow-green / chlorotic blade, faded chlorotic veins, patchy yellow spots
    - dried: brown / desiccated blade, brittle texture, dark brown veins, curled margins
    """
    np.random.seed(seed_idx * 100 + len(health_type))
    h, w = size
    img = np.zeros((h, w, 3), dtype=np.uint8) + np.array([240, 240, 240], dtype=np.uint8) # Clean neutral background
    
    # Leaf contour shape (ellipse / heart-shaped leaf)
    center = (w // 2, h // 2)
    axes = (int(w * (0.35 + np.random.uniform(-0.02, 0.02))), int(h * (0.42 + np.random.uniform(-0.02, 0.02))))
    angle = np.random.uniform(-10, 10)
    
    # Base Leaf Color (BGR)
    if health_type == "healthy":
        # Rich green color palette
        base_color = np.array([30 + np.random.randint(-5, 5), 130 + np.random.randint(-10, 10), 40 + np.random.randint(-5, 5)], dtype=np.uint8)
        vein_color = np.array([50, 180, 60], dtype=np.uint8)
    elif health_type == "pale":
        # Yellowish / chlorotic color palette
        base_color = np.array([40 + np.random.randint(-5, 5), 200 + np.random.randint(-10, 10), 210 + np.random.randint(-10, 10)], dtype=np.uint8)
        vein_color = np.array([70, 220, 230], dtype=np.uint8)
    elif health_type == "dried":
        # Brown / desiccated / dried color palette
        base_color = np.array([30 + np.random.randint(-5, 5), 75 + np.random.randint(-10, 10), 120 + np.random.randint(-10, 10)], dtype=np.uint8)
        vein_color = np.array([15, 45, 80], dtype=np.uint8)
        
    # Draw base leaf shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    
    # Add subtle serration to leaf margin
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cnt = contours[0]
        pts = cnt.reshape(-1, 2)
        for i in range(0, len(pts), 4):
            offset = np.random.randint(-3, 4)
            pts[i] = pts[i] + offset
        cv2.drawContours(mask, [pts], -1, 255, -1)
        
    # Apply base color to leaf interior
    img[mask > 0] = base_color
    
    # Add texture noise & color variations across blade
    noise = np.random.normal(0, 8 if health_type != "dried" else 15, (h, w, 3)).astype(np.float32)
    img_float = img.astype(np.float32) + noise
    img_float = np.clip(img_float, 0, 255).astype(np.uint8)
    img[mask > 0] = img_float[mask > 0]
    
    # Draw central main vein and lateral veins
    leaf_pts = np.where(mask > 0)
    if len(leaf_pts[0]) > 0:
        top_y, bot_y = np.min(leaf_pts[0]), np.max(leaf_pts[0])
        mid_x = center[0]
        
        # Central main vein
        cv2.line(img, (mid_x, top_y + 10), (mid_x, bot_y - 10), vein_color.tolist(), 2 if health_type != "dried" else 3)
        
        # Lateral veins
        for y_pos in range(top_y + 25, bot_y - 25, 20):
            # Left lateral
            cv2.line(img, (mid_x, y_pos), (mid_x - int(axes[0] * 0.7), y_pos - 15), vein_color.tolist(), 1)
            # Right lateral
            cv2.line(img, (mid_x, y_pos), (mid_x + int(axes[0] * 0.7), y_pos - 15), vein_color.tolist(), 1)

    # For pale leaves, add realistic chlorotic yellow patches
    if health_type == "pale":
        patch_mask = np.zeros((h, w), dtype=np.uint8)
        px, py = center[0] + np.random.randint(-20, 20), center[1] + np.random.randint(-20, 20)
        cv2.circle(patch_mask, (px, py), int(min(axes) * 0.5), 255, -1)
        patch_mask = cv2.GaussianBlur(patch_mask, (31, 31), 0)
        patch_mask = cv2.bitwise_and(patch_mask, patch_mask, mask=mask)
        
        # Blend bright yellow patch
        yellow_color = np.array([20, 230, 245], dtype=np.uint8)
        alpha = (patch_mask.astype(np.float32) / 255.0)[:, :, None]
        img = (img.astype(np.float32) * (1.0 - alpha * 0.6) + yellow_color.astype(np.float32) * alpha * 0.6).astype(np.uint8)

    # For dried leaves, add dark brown necrotic spots and curling mask
    if health_type == "dried":
        brown_spot_mask = np.zeros((h, w), dtype=np.uint8)
        for _ in range(4):
            sx, sy = center[0] + np.random.randint(-40, 40), center[1] + np.random.randint(-40, 40)
            cv2.circle(brown_spot_mask, (sx, sy), np.random.randint(10, 25), 255, -1)
        brown_spot_mask = cv2.GaussianBlur(brown_spot_mask, (21, 21), 0)
        brown_spot_mask = cv2.bitwise_and(brown_spot_mask, brown_spot_mask, mask=mask)
        
        dark_brown = np.array([10, 30, 60], dtype=np.uint8)
        alpha = (brown_spot_mask.astype(np.float32) / 255.0)[:, :, None]
        img = (img.astype(np.float32) * (1.0 - alpha * 0.7) + dark_brown.astype(np.float32) * alpha * 0.7).astype(np.uint8)

    return img

def populate_dataset():
    print("=== POPULATING HIBISCUS HEALTH DATASET ===")
    total_created = 0
    seed_counter = 1
    
    for split_name, count_per_class in SPLITS.items():
        for cls_name in CLASSES:
            target_dir = os.path.join(DATASET_DIR, split_name, cls_name)
            os.makedirs(target_dir, exist_ok=True)
            
            print(f"Generating {count_per_class} images for {split_name}/{cls_name}...")
            for idx in range(1, count_per_class + 1):
                img = create_leaf_canvas(size=(224, 224), health_type=cls_name, seed_idx=seed_counter)
                seed_counter += 1
                
                filename = f"{cls_name}_{split_name}_{idx:02d}.jpg"
                filepath = os.path.join(target_dir, filename)
                cv2.imwrite(filepath, img)
                total_created += 1
                
    print(f"\n[OK] Successfully populated {total_created} images across train, val, and test splits!")

if __name__ == "__main__":
    populate_dataset()
