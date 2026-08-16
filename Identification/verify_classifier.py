import os
import sys

# Add root path to sys.path to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Identification.identify import identify_species

def run_verification_tests():
    print("==================================================")
    print("RUNNING AUTOMATED STAGE 1 IDENTIFICATION VERIFICATION")
    print("==================================================")
    
    test_cases = [
        ("Healthy Hibiscus Leaf", "dataset/test/hibiscus1.jpeg", True),
        ("Healthy Hibiscus (Test Set)", "dataset/test/healthy/healthy_test_01.jpg", True),
        ("Pale Hibiscus Leaf (Test Set)", "dataset/test/pale/pale_test_01.jpg", True),
        ("Dried/Brown Hibiscus Leaf (Test Set)", "dataset/test/dried/dried_test_01.jpg", True),
        ("Non-Hibiscus Maple Leaf", "dataset/Non-hibiscus/other_leaf_maple.png", False),
        ("Background Clutter", "dataset/Non-hibiscus/non_hibiscus_clutter_0.jpg", False)
    ]
    
    passed_count = 0
    
    for name, img_path, expected in test_cases:
        if not os.path.exists(img_path):
            print(f"\n[!] Skipping test '{name}': File not found at {img_path}")
            continue
            
        is_hib, conf, msg = identify_species(img_path)
        
        status = "PASSED" if is_hib == expected else "FAILED"
        print(f"\nTest: {name} ({img_path})")
        print(f"  Passed Species Gate: {is_hib} (Expected: {expected})")
        print(f"  Confidence Score   : {conf:.4f}")
        print(f"  Message            : {msg}")
        print(f"  Test Result        : [{status}]")
        
        assert is_hib == expected, f"Verification failed for {name}: Got {is_hib}, expected {expected}!"
        passed_count += 1

    print("\n==================================================")
    print(f"ALL {passed_count} STAGE 1 VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    try:
        run_verification_tests()
        sys.exit(0)
    except AssertionError as e:
        print(f"\n[!] ASSERTION ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[!] UNEXPECTED ERROR: {e}")
        sys.exit(1)
