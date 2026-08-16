import torch
import torch.nn as nn
import torchvision.models as models

# Alphabetical sorting matching PyTorch ImageFolder
CLASSES = ["dried", "healthy", "pale"]
CLASS_TO_IDX = {"dried": 0, "healthy": 1, "pale": 2}
IDX_TO_CLASS = {0: "dried", 1: "healthy", 2: "pale"}

class HibiscusHealthClassifier(nn.Module):
    """
    Stage 2 Health Classifier for Rosa-sinensis (Hibiscus) leaves using MobileNetV2 transfer learning.
    Architecture:
        MobileNetV2 Pretrained Backbone
            ↓
        Global Average Pooling (Built-in)
            ↓
        Linear(1280, 256) → ReLU → Dropout(0.3) → Linear(256, 3)
    """
    def __init__(self, num_classes=3, freeze_backbone=True):
        super(HibiscusHealthClassifier, self).__init__()
        
        # Load pretrained MobileNetV2 backbone across torchvision versions
        try:
            from torchvision.models import MobileNetV2_Weights
            self.backbone = models.mobilenet_v2(weights=MobileNetV2_Weights.DEFAULT)
        except (ImportError, AttributeError):
            self.backbone = models.mobilenet_v2(pretrained=True)
            
        in_features = self.backbone.classifier[1].in_features
        
        # Replace original classifier head with custom head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        if freeze_backbone:
            self.freeze_backbone()
            
    def freeze_backbone(self):
        """Freezes all layers except the custom classifier head."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True
            
    def unfreeze_top_layers(self, num_blocks=4):
        """Unfreezes the top N blocks of MobileNetV2 backbone for fine-tuning."""
        for param in self.backbone.features[-num_blocks:].parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)

def get_model(num_classes=3, freeze_backbone=True):
    model = HibiscusHealthClassifier(num_classes=num_classes, freeze_backbone=freeze_backbone)
    return model
