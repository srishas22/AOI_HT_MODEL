
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image

#SECTION 1: MODELS:

#-------------------------------------------------------------------------------------------------------------------
#                                               ResNet MODEL
#-------------------------------------------------------------------------------------------------------------------

class SiameseModel(nn.Module):
    def __init__(self):
        super().__init__()
        base_model = models.resnet9(pretrained=True)
        base_model.fc = nn.Identity()
        self.backbone = base_model

        self.diff_branch = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Linear(512 + 512 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x1, x2, x_diff):
        f1 = self.backbone(x1)
        f2 = self.backbone(x2)
        f_diff = self.diff_branch(x_diff).view(x_diff.size(0), -1)

        combined = torch.cat([f1, f2, f_diff], dim=1)
        out = self.classifier(combined)
        return out.squeeze(), f1, f2
#-------------------------------------------------------------------------------------------------------------------
#                                               SMALL CNN MODEL
#-------------------------------------------------------------------------------------------------------------------
# Small CNN backbone
class SmallCNN(nn.Module):
    def __init__(self):
        super(SmallCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),  # [B, 16, 224, 224]
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 16, 112, 112]

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),  # [B, 32, 112, 112]
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 32, 56, 56]

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # [B, 64, 56, 56]
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 64, 28, 28]

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1), # [B, 128, 28, 28]
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # [B, 128, 1, 1]
        )

    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)  # Flatten → [B, 128]


# Siamese Network with diff branch
class SiameseSmallCNN(nn.Module):
    def __init__(self):
        super(SiameseSmallCNN, self).__init__()
        self.backbone = SmallCNN()

        # Diff branch for grayscale difference images
        self.diff_branch = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # [B, 16, 224, 224]
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 16, 112, 112]

            nn.Conv2d(16, 32, kernel_size=3, padding=1), # [B, 32, 112, 112]
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # [B, 32, 1, 1]
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(128 + 128 + 32, 128),  # Combine f1, f2, f_diff
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x1, x2, x_diff):
        f1 = self.backbone(x1)       # [B, 128]
        f2 = self.backbone(x2)       # [B, 128]
        f_diff = self.diff_branch(x_diff).view(x_diff.size(0), -1)  # [B, 32]

        combined = torch.cat([f1, f2, f_diff], dim=1)  # [B, 288]
        out = self.classifier(combined)
        return out.squeeze(), f1, f2

# SECTION 2: Contrastive Loss
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, output, label):
        pos = label * output**2
        neg = (1 - label) * (torch.clamp(self.margin - output, min=0))**2
        return torch.mean(pos + neg)

# SECTION 3: Dataset Loader
class PCBDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.diff_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img1 = Image.open(row['image1']).convert("RGB")
        img2 = Image.open(row['image2']).convert("RGB")
        diff = Image.open(row['diff_path']).convert("L")  # grayscale

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        diff = self.diff_transform(diff)

        label = torch.tensor(row['label'], dtype=torch.float32)
        return img1, img2, diff, label