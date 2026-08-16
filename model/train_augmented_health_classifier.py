import os
import sys
import glob
import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

RANDOM_SEED = 42

def set_seeds(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def verify_augmentation_parentage():
    meta_csv = os.path.join(BASE_DIR, "outputs", "augmentation_metadata.csv")
    if not os.path.exists(meta_csv):
        print(f"[!] ERROR: Augmentation metadata missing at {meta_csv}")
        return False
        
    df_meta = pd.read_csv(meta_csv)
    train_orig = set(os.listdir(os.path.join(BASE_DIR, "dataset", "train", "healthy"))) | \
                 set(os.listdir(os.path.join(BASE_DIR, "dataset", "train", "pale"))) | \
                 set(os.listdir(os.path.join(BASE_DIR, "dataset", "train", "dried")))
                 
    orig_in_csv = set(df_meta['original_image'])
    
    leaked = orig_in_csv - train_orig
    if len(leaked) > 0:
        print(f"[!] CRITICAL LEAKAGE ERROR: {len(leaked)} images in metadata were NOT from dataset/train/!")
        return False
        
    print("[OK] Augmentation parentage verified: 100% of augmented images originated from dataset/train/ ONLY.")
    return True

class CombinedHealthDataset(Dataset):
    def __init__(self, image_paths, labels, class_to_idx, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.class_to_idx = class_to_idx
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label_str = self.labels[idx]
        label = self.class_to_idx[label_str]
        
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
            
        return img, label

class MobileNetV2HealthClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(MobileNetV2HealthClassifier, self).__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT
        self.backbone = models.mobilenet_v2(weights=weights)
        
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

def train_augmented_mobilenet():
    print("==================================================")
    print("TRAINING AUGMENTED MOBILENETV2 EXPERIMENT")
    print("==================================================")
    
    set_seeds(RANDOM_SEED)
    
    if not verify_augmentation_parentage():
        print("[!] Aborting training due to leakage check failure.")
        sys.exit(1)
        
    classes = ["dried", "healthy", "pale"] # Alphabetical order matching PyTorch standard
    class_to_idx = {c: i for i, c in enumerate(classes)}
    
    # 1. Collect Combined Training Paths (Original 54 + Augmented 270 = 324)
    train_paths = []
    train_labels = []
    
    for cls in ["healthy", "pale", "dried"]:
        # Original
        orig_paths = glob.glob(os.path.join(BASE_DIR, "dataset", "train", cls, "*.*"))
        # Augmented
        aug_paths = glob.glob(os.path.join(BASE_DIR, "dataset", "augmented_train", cls, "*.*"))
        
        for p in orig_paths:
            train_paths.append(p)
            train_labels.append(cls)
            
        for p in aug_paths:
            train_paths.append(p)
            train_labels.append(cls)
            
    # 2. Collect Validation Paths (12 Original)
    val_paths = []
    val_labels = []
    for cls in ["healthy", "pale", "dried"]:
        v_paths = glob.glob(os.path.join(BASE_DIR, "dataset", "val", cls, "*.*"))
        for p in v_paths:
            val_paths.append(p)
            val_labels.append(cls)
            
    print(f"\nDataset Counts:")
    print(f"  Combined Training Images : {len(train_paths)} (Target: 324)")
    print(f"  Validation Images        : {len(val_paths)} (Target: 12)")
    
    counts_tr = {c: train_labels.count(c) for c in ["healthy", "pale", "dried"]}
    counts_va = {c: val_labels.count(c) for c in ["healthy", "pale", "dried"]}
    print(f"  Training Breakdown       : {counts_tr}")
    print(f"  Validation Breakdown     : {counts_va}")
    
    # Preprocessing transforms
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = CombinedHealthDataset(train_paths, train_labels, class_to_idx, data_transforms)
    val_dataset   = CombinedHealthDataset(val_paths, val_labels, class_to_idx, data_transforms)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training Device: {device}")
    
    model = MobileNetV2HealthClassifier(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    
    # Phase 1: Freeze backbone features
    print("\n--- PHASE 1: Head Training (Backbone Frozen) ---")
    for param in model.backbone.features.parameters():
        param.requires_grad = False
        
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    
    best_val_loss = float('inf')
    best_epoch = 0
    patience = 7
    patience_counter = 0
    
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }
    
    save_model_path = os.path.join(BASE_DIR, "model", "best_health_model_augmented.pth")
    
    total_epochs = 25
    phase1_epochs = 10
    
    for epoch in range(1, total_epochs + 1):
        if epoch == phase1_epochs + 1:
            print("\n--- PHASE 2: Unfreezing Top 3 Feature Blocks ---")
            for param in model.backbone.features[-3:].parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)
            
        # Training loop
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data).item()
            
        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_acc = running_corrects / len(train_dataset)
        
        # Validation loop
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                
                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels.data).item()
                
        epoch_val_loss = val_running_loss / len(val_dataset)
        epoch_val_acc = val_running_corrects / len(val_dataset)
        
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
        print(f"Epoch {epoch:02d}/{total_epochs:02d} | Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}% | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}%")
        
        # Checkpoint based on min val_loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_acc_at_best = epoch_val_acc
            best_train_acc_at_best = epoch_train_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), save_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience and epoch > phase1_epochs:
                print(f"\n[OK] Early stopping triggered at Epoch {epoch} (Patience: {patience})")
                break

    # Save Training Curves Plot
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss", color="blue", linewidth=2)
    plt.plot(history["val_loss"], label="Val Loss", color="orange", linewidth=2)
    plt.axvline(x=best_epoch-1, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
    plt.title("Loss Curves (Augmented MobileNetV2)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Accuracy", color="blue", linewidth=2)
    plt.plot(history["val_acc"], label="Val Accuracy", color="orange", linewidth=2)
    plt.axvline(x=best_epoch-1, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
    plt.title("Accuracy Curves (Augmented MobileNetV2)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(BASE_DIR, "outputs", "augmented_mobilenet_training_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"\n[OK] Saved training curves to: {os.path.relpath(plot_path, BASE_DIR)}")
    
    # Overfitting assessment
    gap = best_train_acc_at_best - best_val_acc_at_best
    if gap > 0.15:
        overfitting_status = f"Evidence of mild overfitting (Train Acc: {best_train_acc_at_best*100:.1f}%, Val Acc: {best_val_acc_at_best*100:.1f}%)"
    else:
        overfitting_status = f"Stable convergence with low generalization gap (Train Acc: {best_train_acc_at_best*100:.1f}%, Val Acc: {best_val_acc_at_best*100:.1f}%)"
        
    print("\n==================================================")
    print("TRAINING SUMMARY & VALIDATION RESULTS")
    print("==================================================")
    print(f"Best Epoch                      : {best_epoch}")
    print(f"Training Acc at Best Epoch      : {best_train_acc_at_best*100:.2f}%")
    print(f"Validation Acc at Best Epoch    : {best_val_acc_at_best*100:.2f}%")
    print(f"Validation Loss at Best Epoch   : {best_val_loss:.6f}")
    print(f"Early Stopping Status           : Triggered at Epoch {epoch} / Completed")
    print(f"Overfitting Assessment          : {overfitting_status}")
    print(f"Note on Validation Uncertainty : Validation set contains 12 images; high metric variance expected.")
    print(f"Saved Model Path                : {os.path.relpath(save_model_path, BASE_DIR)}")
    print("==================================================")

if __name__ == "__main__":
    train_augmented_mobilenet()
