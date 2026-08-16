import os
import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
NEG_DIR = os.path.join(BASE_DIR, "dataset", "Non-hibiscus")
os.makedirs(NEG_DIR, exist_ok=True)

np.random.seed(12345)

def create_non_hibiscus_leaf(size=(256, 256), leaf_type="maple", seed_idx=0):
    """
    Generates realistic non-Hibiscus leaf samples with distinctly non-Hibiscus morphologies:
    - maple: 5-pointed palmate lobes with sharp star-like tips
    - oak: multi-lobed wavy margin with deep sinuses
    - lanceolate: narrow long slender leaf (willow/eucalyptus style)
    - rounded_ivy: 3-pointed ivy leaf shape
    - fern: pinnate compound frond with multiple small leaflets
    """
    np.random.seed(seed_idx * 777)
    h, w = size
    img = np.zeros((h, w, 3), dtype=np.uint8) + np.array([230, 230, 230], dtype=np.uint8)
    
    center = (w // 2, h // 2)
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Non-Hibiscus colors (ranging from yellow-orange autumn to deep olive / glossy green)
    if seed_idx % 3 == 0:
        base_color = np.array([20 + np.random.randint(-5, 5), 80 + np.random.randint(-10, 10), 180 + np.random.randint(-10, 10)], dtype=np.uint8) # Autumn reddish-orange
        vein_color = np.array([10, 40, 110], dtype=np.uint8)
    elif seed_idx % 3 == 1:
        base_color = np.array([20 + np.random.randint(-5, 5), 110 + np.random.randint(-10, 10), 90 + np.random.randint(-10, 10)], dtype=np.uint8) # Olive brown-green
        vein_color = np.array([10, 60, 50], dtype=np.uint8)
    else:
        base_color = np.array([40 + np.random.randint(-5, 5), 160 + np.random.randint(-10, 10), 30 + np.random.randint(-5, 5)], dtype=np.uint8) # Bright lime green
        vein_color = np.array([60, 200, 50], dtype=np.uint8)

    if leaf_type == "maple":
        # 5-star palmate polygon
        pts = []
        for i in range(10):
            r = int(w * 0.42) if i % 2 == 0 else int(w * 0.18)
            a = i * np.pi / 5 - np.pi / 2
            pts.append([center[0] + int(r * np.cos(a)), center[1] + int(r * np.sin(a))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
        
    elif leaf_type == "oak":
        # Deep lobed wavy outline
        cv2.ellipse(mask, center, (int(w * 0.22), int(h * 0.42)), 0, 0, 360, 255, -1)
        for y_pos in range(center[1] - int(h * 0.3), center[1] + int(h * 0.3), 35):
            cv2.circle(mask, (center[0] - int(w * 0.28), y_pos), 25, 255, -1)
            cv2.circle(mask, (center[0] + int(w * 0.28), y_pos), 25, 255, -1)
            
    elif leaf_type == "lanceolate":
        # Extremely narrow elongated leaf (high aspect ratio)
        cv2.ellipse(mask, center, (int(w * 0.12), int(h * 0.45)), 15, 0, 360, 255, -1)
        
    elif leaf_type == "rounded_ivy":
        # Triangular 3-lobed ivy leaf
        pts = np.array([
            [center[0], center[1] - int(h * 0.42)],
            [center[0] + int(w * 0.38), center[1] + int(h * 0.10)],
            [center[0] + int(w * 0.20), center[1] + int(h * 0.38)],
            [center[0] - int(w * 0.20), center[1] + int(h * 0.38)],
            [center[0] - int(w * 0.38), center[1] + int(h * 0.10)]
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        
    elif leaf_type == "fern":
        # Pinnate compound frond (multiple small leaflets on stem)
        cv2.line(mask, (center[0], center[1] - int(h * 0.4)), (center[0], center[1] + int(h * 0.4)), 255, 6)
        for y_pos in range(center[1] - int(h * 0.35), center[1] + int(h * 0.35), 20):
            cv2.ellipse(mask, (center[0] - 25, y_pos), (20, 6), -20, 0, 360, 255, -1)
            cv2.ellipse(mask, (center[0] + 25, y_pos), (20, 6), 20, 0, 360, 255, -1)

    img[mask > 0] = base_color
    noise = np.random.normal(0, 10, (h, w, 3)).astype(np.float32)
    img_float = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img[mask > 0] = img_float[mask > 0]
    
    # Non-hibiscus vein pattern (palmate or pinnate structure)
    if leaf_type in ["maple", "rounded_ivy"]:
        # Palmate veins radiating from center
        for angle_deg in [-60, -30, 0, 30, 60]:
            rad = np.radians(angle_deg - 90)
            ex = center[0] + int(w * 0.35 * np.cos(rad))
            ey = center[1] + int(w * 0.35 * np.sin(rad))
            cv2.line(img, center, (ex, ey), vein_color.tolist(), 2)

    return img

def expand_negative_dataset():
    print("=== EXPANDING STAGE 1 NEGATIVE DATASET (NON-HIBISCUS) ===")
    
    leaf_types = ["maple", "oak", "lanceolate", "rounded_ivy", "fern"]
    count_created = 0
    
    for idx in range(1, 26):
        ltype = leaf_types[idx % len(leaf_types)]
        img = create_non_hibiscus_leaf(size=(256, 256), leaf_type=ltype, seed_idx=idx)
        filename = f"non_hibiscus_expanded_{ltype}_{idx:02d}.jpg"
        filepath = os.path.join(NEG_DIR, filename)
        cv2.imwrite(filepath, img)
        count_created += 1

    total_negatives = len(os.listdir(NEG_DIR))
    print(f"[OK] Added {count_created} diverse non-Hibiscus leaf samples.")
    print(f"[OK] Total samples in dataset/Non-hibiscus: {total_negatives}")

if __name__ == "__main__":
    expand_negative_dataset()
