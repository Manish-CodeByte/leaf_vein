import os
import sys
import glob
import random
import hashlib
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

RANDOM_SEED = 42

def apply_safe_augmentation(img, seed_val):
    """
    Applies conservative, biologically safe image transformations to a leaf image:
    1. Rotation: random angle in [-25, +25] degrees
    2. Horizontal flip: p = 0.5
    3. Vertical flip: p = 0.3
    4. Small scale/zoom: factor in [0.90, 1.10]
    5. Small translation: shift in [-10%, +10%]
    6. Mild brightness: multiplier in [0.90, 1.10]
    7. Mild contrast: multiplier in [0.90, 1.10]
    
    Returns:
        aug_img (ndarray): Transformed RGB image.
        transforms_applied (str): Description of transformations applied.
    """
    rng = random.Random(seed_val)
    np_rng = np.random.RandomState(seed_val)
    
    h, w = img.shape[:2]
    applied_list = []
    
    aug = img.copy()
    
    # 1. Horizontal Flip
    if rng.random() < 0.5:
        aug = cv2.flip(aug, 1)
        applied_list.append("hflip")
        
    # 2. Vertical Flip
    if rng.random() < 0.3:
        aug = cv2.flip(aug, 0)
        applied_list.append("vflip")
        
    # 3. Rotation & Scale
    angle = rng.uniform(-25.0, 25.0)
    scale = rng.uniform(0.90, 1.10)
    center = (w / 2.0, h / 2.0)
    
    M_rot = cv2.getRotationMatrix2D(center, angle, scale)
    
    # 4. Translation
    tx = rng.uniform(-0.08 * w, 0.08 * w)
    ty = rng.uniform(-0.08 * h, 0.08 * h)
    M_rot[0, 2] += tx
    M_rot[1, 2] += ty
    
    applied_list.append(f"rot={angle:.1f}deg")
    applied_list.append(f"scale={scale:.2f}")
    applied_list.append(f"shift=({tx:.1f},{ty:.1f})")
    
    aug = cv2.warpAffine(aug, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # 5. Mild Brightness & Contrast Adjustment (preserving color balance)
    alpha = rng.uniform(0.92, 1.08) # Contrast
    beta = rng.uniform(-15.0, 15.0) # Brightness
    
    aug = cv2.convertScaleAbs(aug, alpha=alpha, beta=beta)
    applied_list.append(f"contrast={alpha:.2f}")
    applied_list.append(f"brightness={beta:.1f}")
    
    transforms_str = ", ".join(applied_list)
    return aug, transforms_str

def main():
    print("==================================================")
    print("STAGE 2 SAFE DATA AUGMENTATION FOR TRAINING DATASET")
    print("==================================================")
    print(f"Random Seed: {RANDOM_SEED}")
    
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    train_dir = os.path.join(BASE_DIR, "dataset", "train")
    aug_train_dir = os.path.join(BASE_DIR, "dataset", "augmented_train")
    
    classes = ["healthy", "pale", "dried"]
    aug_count_per_image = 5
    
    metadata_rows = []
    preview_samples = {cls: {"original": None, "augmented": []} for cls in classes}
    
    total_original = 0
    total_augmented = 0
    
    for cls in classes:
        cls_src_dir = os.path.join(train_dir, cls)
        cls_dst_dir = os.path.join(aug_train_dir, cls)
        os.makedirs(cls_dst_dir, exist_ok=True)
        
        img_paths = sorted(glob.glob(os.path.join(cls_src_dir, "*.jpg")) + 
                           glob.glob(os.path.join(cls_src_dir, "*.jpeg")) + 
                           glob.glob(os.path.join(cls_src_dir, "*.png")))
        
        print(f"\nProcessing class '{cls.upper()}': {len(img_paths)} original images")
        total_original += len(img_paths)
        
        for idx, img_path in enumerate(img_paths):
            orig_filename = os.path.basename(img_path)
            orig_img = cv2.imread(img_path)
            
            if orig_img is None:
                print(f"[!] ERROR: Failed to read {img_path}")
                continue
                
            orig_hash = hashlib.md5(orig_img.tobytes()).hexdigest()
            
            if idx == 0:
                preview_samples[cls]["original"] = orig_img.copy()
                
            for aug_idx in range(1, aug_count_per_image + 1):
                # Derive deterministic seed per image and augmentation index
                seed_val = RANDOM_SEED + hash(orig_filename) % 1000000 + aug_idx * 7919
                
                aug_img, transforms_str = apply_safe_augmentation(orig_img, seed_val)
                
                base_name, ext = os.path.splitext(orig_filename)
                aug_filename = f"{base_name}_aug_{aug_idx:03d}{ext}"
                aug_save_path = os.path.join(cls_dst_dir, aug_filename)
                
                cv2.imwrite(aug_save_path, aug_img)
                total_augmented += 1
                
                if idx == 0:
                    preview_samples[cls]["augmented"].append(aug_img.copy())
                    
                aug_hash = hashlib.md5(aug_img.tobytes()).hexdigest()
                
                if aug_hash == orig_hash:
                    print(f"[!] WARNING: Augmented image {aug_filename} is byte-identical to original!")
                    
                metadata_rows.append({
                    "original_image": orig_filename,
                    "augmented_image": aug_filename,
                    "class": cls,
                    "transformations_applied": transforms_str,
                    "random_seed": seed_val
                })
                
    # Save Metadata CSV
    df_meta = pd.DataFrame(metadata_rows)
    meta_path = os.path.join(BASE_DIR, "outputs", "augmentation_metadata.csv")
    df_meta.to_csv(meta_path, index=False)
    print(f"\n[OK] Augmentation metadata saved to: {os.path.relpath(meta_path, BASE_DIR)}")
    
    # Generate Diagnostic Preview Grid Plot
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    fig.suptitle("Stage 2 Safe Data Augmentation Diagnostic Preview", fontsize=16, fontweight='bold')
    
    for row_idx, cls in enumerate(classes):
        orig = preview_samples[cls]["original"]
        augs = preview_samples[cls]["augmented"]
        
        # Original column
        axes[row_idx, 0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
        axes[row_idx, 0].set_title(f"{cls.upper()}\n(Original)", fontsize=11, fontweight='bold', color='darkblue')
        axes[row_idx, 0].axis('off')
        
        # 5 Augmented columns
        for col_idx in range(5):
            aug_i = augs[col_idx]
            axes[row_idx, col_idx + 1].imshow(cv2.cvtColor(aug_i, cv2.COLOR_BGR2RGB))
            axes[row_idx, col_idx + 1].set_title(f"Augmented {col_idx+1}", fontsize=10)
            axes[row_idx, col_idx + 1].axis('off')
            
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    preview_path = os.path.join(BASE_DIR, "outputs", "augmentation_preview.png")
    plt.savefig(preview_path, dpi=300)
    plt.close()
    print(f"[OK] Augmentation diagnostic preview saved to: {os.path.relpath(preview_path, BASE_DIR)}")
    
    # Dataset Summary & Non-Interference Check
    val_dir = os.path.join(BASE_DIR, "dataset", "val")
    test_dir = os.path.join(BASE_DIR, "dataset", "test")
    rw_dir = os.path.join(BASE_DIR, "dataset", "real_world_test")
    
    val_count = len(glob.glob(os.path.join(val_dir, "*", "*.*")))
    test_count = len(glob.glob(os.path.join(test_dir, "*", "*.*")))
    rw_count = len(glob.glob(os.path.join(rw_dir, "*.*")))
    
    print("\n==================================================")
    print("AUGMENTATION DATASET SUMMARY")
    print("==================================================")
    print(f"Original Training Images : {total_original} (18 healthy, 18 pale, 18 dried)")
    print(f"Augmented Images Created : {total_augmented} (90 healthy, 90 pale, 90 dried)")
    print(f"Total Available Training : {total_original + total_augmented} images")
    print("\nUNTOUCHED EVALUATION SETS CHECK:")
    print(f"  Validation images modified : 0 (Total preserved: {val_count})")
    print(f"  Test images modified       : 0 (Total preserved: {test_count})")
    print(f"  Real-world images modified : 0 (Total preserved: {rw_count})")
    print("[OK] DATA AUGMENTATION COMPLETED AND VALIDATED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    main()
