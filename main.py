import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from model.py import ContrastiveLoss, DataLoader, PCBDataset, SiameseSmallCNN, SmallCNN


# Define transformations for input images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load dataset
csv_file = "dataset/pairs/diffs/updated_dataset.csv"  # this is the updated dataset with diff mask path
dataset = PCBDataset(csv_file, transform=transform)

# Train-validation split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

len(train_loader), len(val_loader)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SiameseSmallCNN().to(device)                  #we can change the model from the given set of models or add another model
criterion = ContrastiveLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 10
threshold = 0.5  

for epoch in range(num_epochs):
    # ---------------- TRAINING ----------------
    model.train()
    total_loss = 0
    correct, total = 0, 0

    for img1, img2, diff, labels in train_loader:
        img1, img2, diff, labels = img1.to(device), img2.to(device), diff.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs, f1, f2 = model(img1, img2, diff)  # outputs = distance
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        # Accuracy
        preds = (outputs > threshold).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / len(train_loader)
    train_acc = correct / total

    # ---------------- VALIDATION ----------------
    model.eval()
    val_loss = 0
    correct, total = 0, 0

    with torch.no_grad():
        for img1, img2, diff, labels in val_loader:
            img1, img2, diff, labels = img1.to(device), img2.to(device), diff.to(device), labels.to(device)

            outputs, f1, f2 = model(img1, img2, diff)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = (outputs > threshold).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss /= len(val_loader)
    val_acc = correct / total

    print(f"Epoch [{epoch+1}/{num_epochs}] - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    

torch.save(model.state_dict(), "siamese_diff_model.pth")
print("Model saved successfully")