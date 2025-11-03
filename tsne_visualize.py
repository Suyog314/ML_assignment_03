import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
import os

# ---- MLP ----
def build_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 30),
        nn.ReLU(),
        nn.Linear(30, 20),
        nn.ReLU(),
        nn.Linear(20, 10)
    )

# ---- Extract 20-neuron layer activations ----
def get_features(model, loader, device, max_samples=2000):
    feats, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            x = imgs.view(-1, 28 * 28)
            x = F.relu(model[1](x))   # 30-neuron
            x = F.relu(model[3](x))   # 20-neuron
            feats.append(x.cpu().numpy())
            labels.append(lbls.numpy())
            if len(labels) * len(lbls) >= max_samples:
                break
    feats = np.concatenate(feats, axis=0)[:max_samples]
    labels = np.concatenate(labels, axis=0)[:max_samples]
    return feats, labels

# ---- t-SNE plot + save ----
def tsne_plot(features, labels, title, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    print(f"t-SNE for {title} ...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced = tsne.fit_transform(features)
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap="tab10", s=10)
    plt.legend(*sc.legend_elements(), title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(title)
    plt.tight_layout()

    filename = title.replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    path = os.path.join(save_dir, filename)
    plt.savefig(path, dpi=300)
    plt.show()
    print(f" Saved plot: {path}\n")

# ---- Main ----
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = "outputs"

    transform = transforms.Compose([transforms.ToTensor()])
    mnist = datasets.MNIST(root="data", train=False, transform=transform, download=True)
    fashion = datasets.FashionMNIST(root="data", train=False, transform=transform, download=True)
    mnist_loader = torch.utils.data.DataLoader(mnist, batch_size=1000, shuffle=False)
    fashion_loader = torch.utils.data.DataLoader(fashion, batch_size=1000, shuffle=False)

    trained = build_mlp().to(device)
    trained.load_state_dict(torch.load("models/mlp_model.pth", map_location=device))
    trained.eval()

    untrained = build_mlp().to(device).eval()

    print("Loaded trained and untrained MLPs.\n")

    mnist_trained, mnist_lbl = get_features(trained, mnist_loader, device)
    mnist_untrained, _ = get_features(untrained, mnist_loader, device)
    fashion_feats, fashion_lbl = get_features(trained, fashion_loader, device)

    tsne_plot(mnist_untrained, mnist_lbl, "MNIST (Untrained MLP - 20 neuron layer)", save_dir)
    tsne_plot(mnist_trained, mnist_lbl, "MNIST (Trained MLP - 20 neuron layer)", save_dir)
    tsne_plot(fashion_feats, fashion_lbl, "Fashion-MNIST (Trained MLP - 20 neuron layer)", save_dir)

    print("Observations:")
    print("- Untrained: scattered random features.")
    print("- Trained: distinct digit clusters.")
    print("- Fashion-MNIST: overlapping clusters, weak generalization.")

if __name__ == "__main__":
    main()
