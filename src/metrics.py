import torch

def accuracy(preds, labels):
    return (preds == labels).float().mean().item()
