import os
import random
from pathlib import Path

import idx2numpy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from medmnist import INFO, OrganAMNIST
from torchvision import transforms
from torchinfo import summary
from torch.utils.data import DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Settings
DATA_FLAG = "organamnist"
BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3

MODEL_OUTPUT_DIR = Path("models")
DATASET_DIR = Path("datasets")
MODEL_OUTPUT_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)

ONNX_PATH = MODEL_OUTPUT_DIR / "organamnist_mlp.onnx"
MODEL_PATH = MODEL_OUTPUT_DIR / "organamnist_mlp.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Dataset information
info = INFO[DATA_FLAG]
n_classes = len(info["label"])
print(f"Dataset: {DATA_FLAG}")
print(f"Number of classes: {n_classes}")

# Load dataset
transform = transforms.Compose([
    transforms.ToTensor(),  # Normalize to [0, 1] and of shape [1, 28, 28]
])

train_dataset = OrganAMNIST(split="train", transform=transform, download=True)
val_dataset = OrganAMNIST(split="val", transform=transform, download=True)
test_dataset = OrganAMNIST(split="test", transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# We start with small model (to make tractable for verifier on a standard machine)
class SmallMLP(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(28 * 28, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x):
        # Training input shape from DataLoader [batch, 1, 28, 28]
        if x.dim() == 4:
            x = x.squeeze(1)  # [batch, 28, 28]

        # Batch case [batch, 28, 28]
        if x.dim() == 3:
            x = x.reshape(x.shape[0], -1)
            return self.net(x)

        # Single image case for Vehicle/ONNX [28, 28]
        if x.dim() == 2:
            x = x.reshape(1, -1)
            return self.net(x).squeeze(0)

        raise ValueError(f"Unexpected input shape: {x.shape}")


model = SmallMLP(n_classes=n_classes).to(device)
summary(model, input_size=(1, 1, 28, 28), col_names=["input_size", "output_size", "num_params"])
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Evaluation function
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.squeeze(1).long().to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item() * labels.size(0)

    accuracy = correct / total
    average_loss = total_loss / total
    return average_loss, accuracy

# Training loop
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.squeeze(1).long().to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        total += labels.size(0)

    train_loss = running_loss / total
    val_loss, val_acc = evaluate(model, val_loader)

    print(
        f"Epoch {epoch:02d}/{EPOCHS:02d} | "
        f"train loss: {train_loss:.4f} | "
        f"val loss: {val_loss:.4f} | "
        f"val acc: {val_acc:.4f}"
    )

test_loss, test_acc = evaluate(model, test_loader)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")

# Export models
torch.save(model.state_dict(), MODEL_PATH)
print(f"Saved PyTorch model to: {MODEL_PATH}")

model_cpu = model.to("cpu")
model_cpu.eval()

# Dummy input has shape [28, 28] so the onnx network expects a single image (not batch)
dummy_input = torch.zeros(28, 28, dtype=torch.float32)
torch.onnx.export(
    model_cpu,
    dummy_input,
    ONNX_PATH,
    input_names=["image"],
    output_names=["logits"],
    opset_version=17,
)

print(f"Saved ONNX model to: {ONNX_PATH}")

# Create idx files from correct test examples
def collect_correct_test_examples(model, loader):
    model.eval()

    correct_images = []
    correct_labels = []

    with torch.no_grad():
        for images, labels in loader:
            labels = labels.squeeze(1).long()

            logits = model(images)
            preds = logits.argmax(dim=1)

            for img, label, pred in zip(images, labels, preds):
                if pred.item() == label.item():
                    # img shape has [1, 28, 28] but save as [28, 28] for Vehicle
                    correct_images.append(img.squeeze(0).numpy().astype(np.float64))
                    correct_labels.append(label.item())

    return np.array(correct_images), np.array(correct_labels, dtype=np.uint8)


correct_images, correct_labels = collect_correct_test_examples(model_cpu, test_loader)
print(f"Correctly classified test examples: {len(correct_images)}")


def save_idx_subset(name: str, images: np.ndarray, labels: np.ndarray, n: int):
    n = min(n, len(images))

    image_path = DATASET_DIR / f"{name}-images.idx"
    label_path = DATASET_DIR / f"{name}-labels.idx"

    idx2numpy.convert_to_file(str(image_path), images[:n])
    idx2numpy.convert_to_file(str(label_path), labels[:n])

    print(f"Saved {n} examples:")
    print(f"  {image_path}")
    print(f"  {label_path}")


save_idx_subset("1", correct_images, correct_labels, 1)
save_idx_subset("2", correct_images, correct_labels, 2)
save_idx_subset("10", correct_images, correct_labels, 10)
save_idx_subset("50", correct_images, correct_labels, 50)
save_idx_subset("100", correct_images, correct_labels, 100)

print("Done.")