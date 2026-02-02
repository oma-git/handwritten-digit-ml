import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from src.model import LogisticRegression
from src.metrics import accuracy
from src.config import RANDOM_SEED, PROCESSED_DATA_DIR
from src.mlp_model import MLP

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def load_dataset(split="train"):
    data = np.load(PROCESSED_DATA_DIR / f"{split}.npz")
    x = torch.tensor(data["x"], dtype = torch.float32)
    y = torch.tensor(data["y"], dtype = torch.float32)
    return x,y

def train_model(model_type="logistic", epochs=10, batch_size=128, lr=0.01):
    set_seed(RANDOM_SEED)

    x,y = load_dataset("train")

    val_size = int(0.1 * len(x))
    train_size = len(x) - val_size

    dataset = TensorDataset(x,y)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    if model_type == "logistic":
        model = LogisticRegression()
    elif model_type == "mlp":
        model = MLP()
    else:
        raise ValueError(f"Unknown model type {model_type}")
    
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb.long())
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                preds = torch.argmax(logits, dim=1)
                all_preds.append(preds)
                all_labels.append(yb)
        
        acc = accuracy(torch.cat(all_preds),torch.cat(all_labels))

        print(f"Epoch {epoch}: val_accuracy = {acc:.4f}")

    return model