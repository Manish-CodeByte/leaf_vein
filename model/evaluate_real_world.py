import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

def evaluate_real_world():
    print("==================================================")
    print("EVALUATING REAL-WORLD GENERALIZATION TEST RESULTS")
    print("==================================================")

    preds_csv = os.path.join(BASE_DIR, "outputs", "real_world_predictions.csv")
    gt_csv = os.path.join(BASE_DIR, "dataset", "real_world_ground_truth.csv")
    outputs_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    if not os.path.exists(preds_csv) or not os.path.exists(gt_csv):
        print("[!] ERROR: Predictions or Ground Truth CSV missing!")
        sys.exit(1)

    df_preds = pd.read_csv(preds_csv)
    df_gt = pd.read_csv(gt_csv)

    # Merge on image_path
    df = pd.merge(df_preds, df_gt, on="image_path")
    
    total_images = len(df)
    print(f"Total Real-World Images Evaluated: {total_images}\n")

    # Evaluate Stage 1 (Species Identifier Gate)
    # Target: true_species == "healthy" (meaning valid Hibiscus leaf) vs "non_hibiscus"
    df["stage1_correct"] = df.apply(
        lambda r: (r["identifier_prediction"] == "Hibiscus" and r["true_species"] == "healthy") or
                  (r["identifier_prediction"] == "Non-Hibiscus" and r["true_species"] == "non_hibiscus"),
        axis=1
    )
    
    # Evaluate End-to-End Pipeline Outcome:
    # Expected outcomes:
    # - Non-hibiscus: "Not a Rosa-sinensis leaf" (Stage 1 REJECT)
    # - Hibiscus (healthy/pale/dried): "Hibiscus leaf — HEALTHY / PALE / DRIED"
    def evaluate_verdict(row):
        if row["true_species"] == "non_hibiscus":
            return row["identifier_prediction"] == "Non-Hibiscus"
        else:
            # Physical Hibiscus leaf of health status row["true_health"]
            if row["identifier_prediction"] != "Hibiscus":
                return False # Wrongly rejected at Stage 1
            return row["health_prediction"].lower() == row["true_health"].lower()

    df["pipeline_correct"] = df.apply(evaluate_verdict, axis=1)

    correct_count = sum(df["pipeline_correct"])
    incorrect_count = total_images - correct_count
    pipeline_acc = (correct_count / total_images) * 100.0

    print("--------------------------------------------------")
    print(f"END-TO-END PIPELINE REAL-WORLD PERFORMANCE")
    print("--------------------------------------------------")
    print(f"Total Tested: {total_images}")
    print(f"Correct     : {correct_count}/{total_images}")
    print(f"Incorrect   : {incorrect_count}/{total_images}")
    print(f"Accuracy    : {pipeline_acc:.2f}%\n")

    # Map Ground Truth and Predicted End-to-End Labels for Scikit-Learn Metrics
    labels = ["non_hibiscus", "healthy", "pale", "dried"]
    
    def get_actual_label(row):
        return row["true_species"] if row["true_species"] == "non_hibiscus" else row["true_health"].lower()

    def get_pred_label(row):
        if row["identifier_prediction"] == "Non-Hibiscus":
            return "non_hibiscus"
        return row["health_prediction"].lower()

    df["actual_label"] = df.apply(get_actual_label, axis=1)
    df["pred_label"] = df.apply(get_pred_label, axis=1)

    clf_report = classification_report(df["actual_label"], df["pred_label"], labels=labels, digits=4, zero_division=0)
    print("Real-World Classification Report:")
    print(clf_report)

    # Save classification report to outputs/real_world_classification_report.txt
    report_path = os.path.join(outputs_dir, "real_world_classification_report.txt")
    with open(report_path, "w") as f:
        f.write("REAL-WORLD GENERALIZATION TEST EVALUATION REPORT\n")
        f.write("==================================================\n")
        f.write(f"Total Tested: {total_images}\n")
        f.write(f"Correct Predictions: {correct_count}/{total_images}\n")
        f.write(f"Incorrect Predictions: {incorrect_count}/{total_images}\n")
        f.write(f"Overall Pipeline Accuracy: {pipeline_acc:.2f}%\n\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write(clf_report)
    print(f"Saved report to: {report_path}")

    # Generate Confusion Matrix
    cm = confusion_matrix(df["actual_label"], df["pred_label"], labels=labels)
    print("Real-World Confusion Matrix:")
    print(cm)

    # Save confusion matrix plot to outputs/real_world_confusion_matrix.png
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=labels, yticklabels=labels,
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
    plt.ylabel("True Label", fontsize=12, fontweight="bold")
    plt.title(f"Real-World Generalization Confusion Matrix\n(Overall Accuracy: {pipeline_acc:.1f}%)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    cm_path = os.path.join(outputs_dir, "real_world_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to: {cm_path}")

if __name__ == "__main__":
    evaluate_real_world()
