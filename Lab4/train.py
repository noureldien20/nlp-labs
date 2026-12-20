from pathlib import Path

import torch
from torch import nn

from checkpoint import save_checkpoint
from config import TransformerConfig
from data import load_data
from transformer.model import Transformer

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


def compute_loss(logits, labels, pad_id):
    logits_flat = logits.reshape(-1, logits.size(-1))
    labels_flat = labels.reshape(-1)
    loss = nn.functional.cross_entropy(logits_flat, labels_flat, ignore_index=pad_id)
    return loss


def train_one_epoch(model, loader, optimizer, pad_id, device):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        batch = {name: x.to(device) for name, x in batch.items()}
        optimizer.zero_grad()
        logits = model(batch["src"], batch["src_mask"], batch["decoder_input"], batch["tgt_mask"])
        loss = compute_loss(logits, batch["labels"], pad_id)
        loss.backward()
        optimizer.step()
        tokens = (batch["labels"] != pad_id).sum().item()
        total_loss += loss.item() * tokens
        total_tokens += tokens
    return total_loss / total_tokens


def evaluate_loss(model, loader, pad_id, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {name: x.to(device) for name, x in batch.items()}
            logits = model(batch["src"], batch["src_mask"], batch["decoder_input"], batch["tgt_mask"])
            loss = compute_loss(logits, batch["labels"], pad_id)
            tokens = (batch["labels"] != pad_id).sum().item()
            total_loss += loss.item() * tokens
            total_tokens += tokens
    return total_loss / total_tokens


def train(config, name="transformer", seed=42):
    torch.manual_seed(seed)
    loaders, tokenizers = load_data(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    CHECKPOINTS.mkdir(exist_ok=True)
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
