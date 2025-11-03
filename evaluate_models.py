import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np
import os

# ---- MLP (same structure as training) ----
def build_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 30),
        nn.ReLU(),
        nn.Linear(30, 20),
        nn.ReLU(),
        nn.Linear(20, 10)
    )

# ---- Load MNIST ----
transform = transforms.Compose([transforms.ToTensor()])
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)

X_train = train_data.data.numpy().reshape(-1, 28*28) / 255.0
y_train = train_data.targets.numpy()
X_test = test_data.data.numpy().reshape(-1, 28*28) / 255.0
y_test = test_data.targets.numpy()

# ---- Load trained MLP ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_mlp().to(device)
model.load_state_dict(torch.load("models/mlp_model.pth", map_location=device))
model.eval()

# ---- Evaluate MLP ----
y_true, y_pred = [], []
with torch.no_grad():
    for i in range(0, len(X_test), 1000):
        x = torch.tensor(X_test[i:i+1000], dtype=torch.float32).to(device)
        y = torch.tensor(y_test[i:i+1000], dtype=torch.long).to(device)
        out = model(x)
        _, p = torch.max(out, 1)
        y_true.extend(y.cpu().numpy())
        y_pred.extend(p.cpu().numpy())

mlp_acc = accuracy_score(y_true, y_pred)
mlp_f1 = f1_score(y_true, y_pred, average='macro')
mlp_cm = confusion_matrix(y_true, y_pred)

print("MLP Accuracy:", round(mlp_acc, 4))
print("MLP F1:", round(mlp_f1, 4))

# ---- Random Forest ----
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)
rf_f1 = f1_score(y_test, rf_preds, average='macro')
rf_cm = confusion_matrix(y_test, rf_preds)

# ---- Logistic Regression ----
lr = LogisticRegression(max_iter=200, n_jobs=-1)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_preds)
lr_f1 = f1_score(y_test, lr_preds, average='macro')
lr_cm = confusion_matrix(y_test, lr_preds)

# ---- Print comparison ----
print("\nModel Comparison (on MNIST test set)")
print("-------------------------------------")
print(f"MLP Accuracy: {mlp_acc:.4f}, F1: {mlp_f1:.4f}")
print(f"RF  Accuracy: {rf_acc:.4f}, F1: {rf_f1:.4f}")
print(f"LR  Accuracy: {lr_acc:.4f}, F1: {lr_f1:.4f}")

# ---- Confusion matrices ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, cm, title in zip(axes, [mlp_cm, rf_cm, lr_cm], ["MLP", "Random Forest", "Logistic Regression"]):
    ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False)
    ax.set_title(title)
plt.tight_layout()
plt.show()

# ---- Quick observations ----
print("\nObservations:")
print("- MLP learns digit features, handles curves better.")
print("- RF generalizes but can overfit; slower for large data.")
print("- LR is fast, linear, often misclassifies 5/8/9 due to shape similarity.")
