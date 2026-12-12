"""
Cricket batting shot classifier - baseline (transfer learning with MobileNetV2).

Expected folder layout:
    data/train/<class_name>/*.jpg
    data/val/<class_name>/*.jpg
    data/test/<class_name>/*.jpg

Install:  pip install torch torchvision scikit-learn matplotlib seaborn
Run in Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "data"
BATCH_SIZE = 32
EPOCHS = 3
LR = 1e-3
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print("Using device:", DEVICE)

# ---------- 1. Data ----------
# Note: no horizontal flip. Flipping turns a right-hander's shot into a
# left-hander's, which can confuse the model unless your data has both.
imagenet_norm = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    imagenet_norm,
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    imagenet_norm,
])

train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", train_tf)
val_ds = datasets.ImageFolder(f"{DATA_DIR}/val", eval_tf)
test_ds = datasets.ImageFolder(f"{DATA_DIR}/test", eval_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=0)

class_names = train_ds.classes
print("Classes:", class_names)

# ---------- 2. Model ----------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# Freeze the pretrained feature extractor, train only the new classifier head
for p in model.features.parameters():
    p.requires_grad = False

model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)


# ---------- 3. Train / evaluate helpers ----------
def run_epoch(loader, train=False):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


# ---------- 4. Training loop ----------
history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
best_val = 0.0

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_dl, train=True)
    va_loss, va_acc = run_epoch(val_dl, train=False)
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)
    print(f"Epoch {epoch:02d} | train acc {tr_acc:.3f} | val acc {va_acc:.3f}")

    if va_acc > best_val:
        best_val = va_acc
        torch.save(model.state_dict(), "best_model.pt")

# ---------- 5. Final test evaluation ----------
model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        preds = model(x.to(DEVICE)).argmax(1).cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(y.tolist())

print("\nTest results:")
print(classification_report(all_labels, all_preds, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Cricket shot classifier - confusion matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# Training curves
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history["train_acc"], label="train")
plt.plot(history["val_acc"], label="val")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history["train_loss"], label="train")
plt.plot(history["val_loss"], label="val")
plt.title("Loss")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("Saved confusion_matrix.png and training_curves.png")
