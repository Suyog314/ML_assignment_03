import torch, torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt, seaborn as sns, time, os

def load_data():
    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(3),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    test = datasets.MNIST(root="./data", train=False, download=True, transform=t)
    return torch.utils.data.DataLoader(test, batch_size=256, shuffle=False)

def build_cnn():
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten()
    )
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        out = model(dummy)
        flatten_size = out.shape[1]
    model.extend([
        nn.Linear(flatten_size, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ])
    return model

def evaluate(model, loader, device):
    model.to(device).eval()
    y_true, y_pred = [], []
    s = time.time()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            y_true += y.cpu().tolist()
            y_pred += preds.cpu().tolist()
    e = time.time()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred)
    params = sum(p.numel() for p in model.parameters())
    return acc, f1, cm, params, e - s

def plot_cm(cm, title, filename):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    os.makedirs("output", exist_ok=True)
    plt.savefig(f"output/{filename}")
    plt.close()

def main():
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {d}")
    loader = load_data()

    cnn = build_cnn()
    if os.path.exists("models/cnn_model.pth"):
        cnn.load_state_dict(torch.load("models/cnn_model.pth", map_location=d))
    cnn = cnn.to(d)
    cnn[0] = nn.Conv2d(3, 32, 3, padding=1)

    alex = models.alexnet(weights="IMAGENET1K_V1")
    alex.classifier[6] = nn.Linear(4096, 10)

    mob = models.mobilenet_v2(weights="IMAGENET1K_V1")
    mob.classifier[1] = nn.Linear(mob.last_channel, 10)

    for name, model in [("CNN", cnn), ("AlexNet", alex), ("MobileNetV2", mob)]:
        acc, f1, cm, params, t = evaluate(model, loader, d)
        print(f"\n{name}:")
        print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}, Params: {params/1e6:.2f}M, Time: {t:.2f}s")
        plot_cm(cm, f"{name} Confusion Matrix", f"{name.lower()}_cm.png")

if __name__ == "__main__":
    main()
