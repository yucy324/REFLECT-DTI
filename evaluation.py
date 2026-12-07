import numpy as np
import torch
from torch.utils.data import DataLoader


def evaluate_model_with_clip(model, dataset, criterion, device, batch_size=64):
    from sklearn.metrics import (
        roc_curve,
        auc,
        precision_recall_curve,
        average_precision_score,
        f1_score,
    )

    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    running_loss = 0.0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)["logits"]
            loss = criterion(logits, y)
            running_loss += loss.item()
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs[:, 1].cpu().numpy())
            all_labels.append(y.cpu().numpy())
            _, predicted = torch.max(logits.data, 1)
            all_preds.append(predicted.cpu().numpy())
            total += y.size(0)
            correct += (predicted == y).sum().item()
    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    aupr = average_precision_score(all_labels, all_probs)
    f1 = f1_score(all_labels, all_preds)
    return (avg_loss, accuracy, roc_auc, fpr, tpr, aupr, precision, recall, f1)


def metrics(net, dataset, batch):
    v = evaluate_model_with_clip(
        net, dataset, torch.nn.CrossEntropyLoss(), next(net.parameters()).device, batch_size=batch
    )
    return dict(loss=v[0], accuracy=v[1], auc=v[2], aupr=v[5], f1=v[8])


def apply_train_statistics(features, stats):
    mean, std = stats
    return (features - mean) / torch.where(std == 0, torch.ones_like(std), std)
