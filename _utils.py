import pandas as pd
import numpy as np
import torch

def _prediction(loader, model, device):
    model.eval()
    saved_preds = []
    true_label = []

    with torch.inference_mode():
        for X, y in loader:
            y_pred = model(X)
            saved_preds += y_pred.cpu().tolist()
            true_label += y.detach().cpu()

        model.train()
        return saved_preds, true_label

