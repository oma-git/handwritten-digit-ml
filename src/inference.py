import torch
import numpy as np
from src.model import LogisticRegression
from src.config import PROCESSED_DATA_DIR, BASE_DIR

MODEL_PATH = BASE_DIR / "models/logistic_regression.pt"
OUTPUT_PATH = BASE_DIR / "predictions.npy"

def load_model(path=MODEL_PATH):
    model = LogisticRegression()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model

def load_test_data():
    data = np.load(PROCESSED_DATA_DIR / "test.npz")
    x = torch.tensor(data["x"], dtype = torch.float32)
    return x

def predict (model, x):
    with torch.no_grad():
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
    return preds.numpy()

def save_predictions(preds, path=OUTPUT_PATH):
    np.save(path, preds)
    print(f"Saved predictions to {path}")