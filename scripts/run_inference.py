import torch
from src.inference import load_test_data, predict, save_predictions
from src.mlp_model import MLP
from src.config import BASE_DIR

MODEL_PATH = BASE_DIR / "models" / "mlp_model.pt"
OUTPUT_PATH = BASE_DIR / "predictions.npy"

def load_model(path=MODEL_PATH):
    model = MLP()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model

def main():
    model = load_model()
    x_test = load_test_data()
    preds = predict(model, x_test)
    save_predictions(preds, path=OUTPUT_PATH)

if __name__ == "__main__":
    main()