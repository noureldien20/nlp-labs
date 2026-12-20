import torch

from shared.checkpoint import save_checkpoint
from shared.config import CHECKPOINTS_DIR
from shared.data import load_data
from shared.training import evaluate_loss, train_one_epoch
from transformer.config import TransformerConfig
from transformer.model.model import Transformer

CHECKPOINTS = CHECKPOINTS_DIR / "transformer"


def train(config, name="transformer", seed=42):
    torch.manual_seed(seed)
    loaders, tokenizers = load_data(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(config.max_epochs):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, config.pad_id, device)
        val_loss = evaluate_loss(model, loaders["validation"], config.pad_id, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch + 1}/{config.max_epochs}, Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")

        save_checkpoint(CHECKPOINTS / f"{name}_last.pt", model, optimizer, epoch, config, history)
        if val_loss == min(history["val_loss"]):
            save_checkpoint(CHECKPOINTS / f"{name}_best.pt", model, optimizer, epoch, config, history)
    return history


if __name__ == "__main__":
    train(TransformerConfig())
