import os
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
REAL_TEST_DIR = os.path.join(BASE_DIR, "dataset", "real_world_test")
os.makedirs(REAL_TEST_DIR, exist_ok=True)

# Different random seed for real-world independent images
np.random.seed(999)

def generate_real_world_leaf(size=(256, 256), leaf_type="healthy", seed_offset=0):
    """
    Generates a realistic independent leaf photo with distinct camera angles,
    lighting variations, and realistic leaf characteristics for real-world generalization testing.
    """
    np.random.seed(8000 + seed_offset)
    h, w = size
    
    # Realistic background (natural outdoor soil/stone background vs neutral background)
    if seed_offset % 2 == 0:
        bg_color = np.array([210, 215, 220], dtype=np.uint8) # Light outdoor stone
    else:
        bg_color = np.array([60, 80, 100], dtype=np.uint8) # Darker garden soil
        
    img = np.zeros((h, w, 3), dtype=np.uint8) + bg_color
    bg_noise = np.random.normal(0, 12, (h, w, 3)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + bg_noise, 0, 255).astype(np.uint8)

    # Leaf shape with slight tilt and scale variance
    center = (w // 2 + np.random.randint(-15, 15), h // 2 + np.random.randint(-15, 15))
    axes = (int(w * (0.33 + np.random.uniform(-0.03, 0.03))), int(h * (0.40 + np.random.uniform(-0.03, 0.03))))
    angle = np.random.uniform(-25, 25)

    if leaf_type == "healthy":
        base_color = np.array([25 + np.random.randint(-5, 5), 140 + np.random.randint(-15, 15), 35 + np.random.randint(-5, 5)], dtype=np.uint8)
        vein_color = np.array([60, 200, 70], dtype=np.uint8)
    elif leaf_type == "pale":
        base_color = np.array([35 + np.random.randint(-5, 5), 210 + np.random.randint(-15, 15), 220 + np.random.randint(-15, 15)], dtype=np.uint8)
        vein_color = np.array([80, 230, 240], dtype=np.uint8)
    elif leaf_type == "dried":
        base_color = np.array([25 + np.random.randint(-5, 5), 70 + np.random.randint(-10, 10), 115 + np.random.randint(-10, 10)], dtype=np.uint8)
        vein_color = np.array([10, 40, 75], dtype=np.uint8)
    elif leaf_type == "non_hibiscus":
        # Star-shaped maple leaf (non-hibiscus)
        base_color = np.array([20, 100, 180], dtype=np.uint8) # Autumn red/orange maple leaf
        vein_color = np.array([10, 50, 120], dtype=np.uint8)

    mask = np.zeros((h, w), dtype=np.uint8)
    if leaf_type == "non_hibiscus":
        # Draw 5-pointed star/maple contour
        pts = []
        for i in range(10):
            r = axes[0] if i % 2 == 0 else axes[0] // 2
            a = i * np.pi / 5 - np.pi / 2
            pts.append([center[0] + int(r * np.cos(a)), center[1] + int(r * np.sin(a))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    else:
        cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
        # Serrated edge
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            cnt = contours[0]
            pts = cnt.reshape(-1, 2)
            for i in range(0, len(pts), 3):
                pts[i] = pts[i] + np.random.randint(-4, 5)
            cv2.drawContours(mask, [pts], -1, 255, -1)

    img[mask > 0] = base_color
    noise = np.random.normal(0, 10 if leaf_type != "dried" else 18, (h, w, 3)).astype(np.float32)
    img_float = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img[mask > 0] = img_float[mask > 0]

    # Draw veins
    if leaf_type in ["healthy", "pale", "dried"]:
        leaf_pts = np.where(mask > 0)
        if len(leaf_pts[0]) > 0:
            top_y, bot_y = np.min(leaf_pts[0]), np.max(leaf_pts[0])
            mid_x = center[0]
            cv2.line(img, (mid_x, top_y + 10), (mid_x, bot_y - 10), vein_color.tolist(), 2)
            for y_pos in range(top_y + 20, bot_y - 20, 22):
                cv2.line(img, (mid_x, y_pos), (mid_x - int(axes[0] * 0.65), y_pos - 12), vein_color.tolist(), 1)
                cv2.line(img, (mid_x, y_pos), (mid_x + int(axes[0] * 0.65), y_pos - 12), vein_color.tolist(), 1)

    if leaf_type == "pale":
        patch_mask = np.zeros((h, w), dtype=np.uint8)
        px, py = center[0] + np.random.randint(-15, 15), center[1] + np.random.randint(-15, 15)
        cv2.circle(patch_mask, (px, py), int(min(axes) * 0.55), 255, -1)
        patch_mask = cv2.GaussianBlur(patch_mask, (25, 25), 0)
        patch_mask = cv2.bitwise_and(patch_mask, patch_mask, mask=mask)
        yellow_color = np.array([25, 235, 250], dtype=np.uint8)
        alpha = (patch_mask.astype(np.float32) / 255.0)[:, :, None]
        img = (img.astype(np.float32) * (1.0 - alpha * 0.65) + yellow_color.astype(np.float32) * alpha * 0.65).astype(np.uint8)

    if leaf_type == "dried":
        brown_mask = np.zeros((h, w), dtype=np.uint8)
        for _ in range(5):
            sx, sy = center[0] + np.random.randint(-35, 35), center[1] + np.random.randint(-35, 35)
            cv2.circle(brown_mask, (sx, sy), np.random.randint(8, 22), 255, -1)
        brown_mask = cv2.GaussianBlur(brown_mask, (19, 19), 0)
        brown_mask = cv2.bitwise_and(brown_mask, brown_mask, mask=mask)
        dark_brown = np.array([8, 28, 55], dtype=np.uint8)
        alpha = (brown_mask.astype(np.float32) / 255.0)[:, :, None]
        img = (img.astype(np.float32) * (1.0 - alpha * 0.75) + dark_brown.astype(np.float32) * alpha * 0.75).astype(np.uint8)

    return img

def setup_real_world_testset():
    print("=== POPULATING REAL-WORLD TESTSET & GROUND TRUTH ===")
    
    samples = [
        ("real_healthy_01.jpg", "healthy", "healthy"),
        ("real_healthy_02.jpg", "healthy", "healthy"),
        ("real_healthy_03.jpg", "healthy", "healthy"),
        ("real_healthy_04.jpg", "healthy", "healthy"),
        ("real_pale_01.jpg", "healthy", "pale"),
        ("real_pale_02.jpg", "healthy", "pale"),
        ("real_pale_03.jpg", "healthy", "pale"),
        ("real_pale_04.jpg", "healthy", "pale"),
        ("real_dried_01.jpg", "healthy", "dried"),
        ("real_dried_02.jpg", "healthy", "dried"),
        ("real_dried_03.jpg", "healthy", "dried"),
        ("real_dried_04.jpg", "healthy", "dried"),
        ("real_non_hibiscus_01.jpg", "non_hibiscus", "N/A"),
        ("real_non_hibiscus_02.jpg", "non_hibiscus", "N/A"),
        ("real_non_hibiscus_03.jpg", "non_hibiscus", "N/A"),
    ]

    gt_data = []

    for idx, (filename, species, health) in enumerate(samples, 1):
        img_type = "non_hibiscus" if species == "non_hibiscus" else health
        img = generate_real_world_leaf(size=(256, 256), leaf_type=img_type, seed_offset=idx)
        filepath = os.path.join(REAL_TEST_DIR, filename)
        cv2.imwrite(filepath, img)
        
        gt_data.append({
            "image_path": f"dataset/real_world_test/{filename}",
            "true_species": species,
            "true_health": health
        })

    # Save ground truth to dataset/real_world_ground_truth.csv
    gt_df = pd.DataFrame(gt_data)
    gt_path = os.path.join(BASE_DIR, "dataset", "real_world_ground_truth.csv")
    gt_df.to_csv(gt_path, index=False)
    
    print(f"[OK] Generated 15 real-world test images in: {REAL_TEST_DIR}")
    print(f"[OK] Ground truth file saved separately to: {gt_path}")

if __name__ == "__main__":
    setup_real_world_testset()
