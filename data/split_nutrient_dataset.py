import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

def split_nutrient_dataset_by_plant():
    """
    Performs group-based splitting by plant_id so that multiple leaves
    from the same physical plant NEVER leak across train, val, or test sets.
    """
    print("==================================================")
    print("NUTRIENT DATASET GROUP-BASED SPLITTING (PLANT_ID)")
    print("==================================================")
    
    meta_path = os.path.join(BASE_DIR, "dataset", "nutrient_development", "metadata.csv")
    if not os.path.exists(meta_path):
        print(f"[!] ERROR: Metadata file missing at {meta_path}")
        sys.exit(1)
        
    df_meta = pd.read_csv(meta_path)
    
    if len(df_meta) == 0:
        print("\n[!] DATASET STATUS: No nutrient-labelled images are currently available.")
        print("    Group-based split cannot be performed until genuine metadata rows are populated.")
        print("    Data leakage prevention rule enforced: All leaves from the same plant_id will remain grouped.")
        print("==================================================")
        return
        
    if 'plant_id' not in df_meta.columns or df_meta['plant_id'].isnull().all():
        print("[!] ERROR: 'plant_id' column is missing or empty in metadata.csv! Grouped splitting impossible.")
        sys.exit(1)
        
    unique_plants = df_meta['plant_id'].dropna().unique()
    print(f"Total Unique Plants Found: {len(unique_plants)}")
    print(f"Total Leaf Images Found  : {len(df_meta)}")
    
    np.random.seed(42)
    shuffled_plants = np.random.permutation(unique_plants)
    
    n_plants = len(shuffled_plants)
    n_train = int(n_plants * 0.70)
    n_val   = int(n_plants * 0.15)
    
    train_plants = set(shuffled_plants[:n_train])
    val_plants   = set(shuffled_plants[n_train:n_train + n_val])
    test_plants  = set(shuffled_plants[n_train + n_val:])
    
    df_train = df_meta[df_meta['plant_id'].isin(train_plants)]
    df_val   = df_meta[df_meta['plant_id'].isin(val_plants)]
    df_test  = df_meta[df_meta['plant_id'].isin(test_plants)]
    
    print("\nGrouped Split Summary:")
    print(f"  Train Plants: {len(train_plants)} | Train Images: {len(df_train)}")
    print(f"  Val Plants  : {len(val_plants)}   | Val Images  : {len(df_val)}")
    print(f"  Test Plants : {len(test_plants)}  | Test Images : {len(df_test)}")
    
    # Verify 0 plant leakage
    leak_tv = train_plants.intersection(val_plants)
    leak_tt = train_plants.intersection(test_plants)
    leak_vt = val_plants.intersection(test_plants)
    
    if len(leak_tv) == 0 and len(leak_tt) == 0 and len(leak_vt) == 0:
        print("\n[OK] VERIFIED CLEAN: Zero plant_id overlap across train, val, and test splits!")
    else:
        print("[!] CRITICAL LEAKAGE DETECTED across splits!")
        
    print("==================================================")

if __name__ == "__main__":
    split_nutrient_dataset_by_plant()
