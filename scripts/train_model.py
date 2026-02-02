import torch
from src.train import train_model
from src.config import BASE_DIR

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    model = train_model(model_type="mlp", epochs=15, lr=0.05)
    path = MODEL_DIR / "mlp_model.pt"
    torch.save(model.state_dict(), path)
    print(f"Saved model to {path}")

if __name__ == "__main__":
    main()