import torch
import numpy as np
import matplotlib.pyplot as plt

def plot_decision_boundary(model, X, y):
    model.eval()

    device = next(model.parameters()).device

    X = X.to(device)
    y = y.to(device)

    x_min, x_max = X[:, 0].min().item() - 0.1, X[:, 0].max().item() + 0.1
    y_min, y_max = X[:, 1].min().item() - 0.1, X[:, 1].max().item() + 0.1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )

    X_to_pred = torch.from_numpy(
        np.column_stack((xx.ravel(), yy.ravel()))
    ).float().to(device)

    with torch.inference_mode():
        logits = model(X_to_pred).squeeze()
        preds = torch.round(torch.sigmoid(logits))

    preds = preds.cpu().numpy().reshape(xx.shape)

    plt.contourf(xx, yy, preds, alpha=0.5)
    plt.scatter(
        X[:, 0].cpu(),
        X[:, 1].cpu(),
        c=y.cpu(),
        cmap=plt.cm.RdYlBu,
        edgecolors="k"
    )