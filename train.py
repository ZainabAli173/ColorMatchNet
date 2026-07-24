import os
import torch
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim

from dataset import ColorDataset
from model import ColorMatchModel

# Use CPU cores
torch.set_num_threads(4)

# Dataset path
dataset_path = "dataset"

print("Loading Dataset...")
dataset = ColorDataset(dataset_path)
print("Dataset Loaded")
print("Dataset Length:", len(dataset))

# Train/Test Split
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

print("Creating Train/Test Split...")
train_data, test_data = random_split(dataset, [train_size, test_size])
print("Split Done")

# DataLoaders
print("Creating DataLoaders...")

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

print("DataLoaders Ready")

# Model
print("Loading Model...")
model = ColorMatchModel()
print("Model Ready")

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

model.to(device)

# Loss Function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# ===============================
# Resume Training (Checkpoint)
# ===============================

epochs = 10
start_epoch = 0

if os.path.exists("checkpoint.pth"):
    print("Loading Checkpoint...")

    checkpoint = torch.load("checkpoint.pth", map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"] + 1

    print(f"Resuming from Epoch {start_epoch + 1}")

print("Starting Training...")

# ===============================
# Training Loop
# ===============================

for epoch in range(start_epoch, epochs):

    model.train()
    total_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Batch {batch_idx + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{epochs} Completed | "
        f"Average Loss: {avg_loss:.4f}"
    )

    # Save Checkpoint
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, "checkpoint.pth")

    print("Checkpoint Saved")




   

# ===============================
# Save Final Model
# ===============================

torch.save(model.state_dict(), "color_match_model.pth")

print("Training Completed!")
print("Final model saved as color_match_model.pth")