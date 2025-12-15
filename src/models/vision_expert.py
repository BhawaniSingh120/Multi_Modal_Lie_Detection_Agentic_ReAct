import torch
import torch.nn as nn
from torchvision import models

class VisionExpert(nn.Module):
    def __init__(self, pretrained=True):
        super(VisionExpert, self).__init__()
        # Load ResNet50
        # Use weights=ResNet50_Weights.DEFAULT if available, else pretrained=True
        try:
            from torchvision.models import ResNet50_Weights
            self.resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        except ImportError:
            self.resnet = models.resnet50(pretrained=pretrained)
        
        # Freeze early layers (optional, but good for small datasets)
        for param in self.resnet.parameters():
            param.requires_grad = False
            
        # Replace the last FC layer
        # ResNet50 fc input is 2048
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1), # Binary classification: 0 (Truth) or 1 (Lie)
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: (Batch, C, H, W)
        return self.resnet(x)

if __name__ == "__main__":
    # Test
    model = VisionExpert()
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Vision Output: {output.item()}")
