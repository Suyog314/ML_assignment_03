# main.py
# Main controller for Question 3.1 (MLP on MNIST)
import torch
import os
from train_mlp import train_mlp
from evaluate_models import compare_with_baselines
from visualize_tsne import visualize_tsne, visualize_cross_domain

MODEL_PATH = "models/mlp_model.pth"

def main():
    # Check if model already exists
    if not os.path.exists(MODEL_PATH):
        print("No trained model found — starting training...")
        model = train_mlp(save_path=MODEL_PATH)
    else:
        print(" Found saved model — loading it instead of retraining.")
        from train_mlp import MLP
        model = MLP()
        model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
        model.eval()

    # Step 2: Compare with Random Forest & Logistic Regression
    print("\n Comparing with classical baselines...")
    compare_with_baselines(model)

    # Step 3: t-SNE visualizations
    print("\n Generating t-SNE visualizations...")
    visualize_tsne(model, trained=True)
    visualize_tsne(model, trained=False)

    # Step 4: Cross-domain (Fashion-MNIST)
    print("\n Testing trained MLP on Fashion-MNIST...")
    visualize_cross_domain(model)

if __name__ == "__main__":
    main()
