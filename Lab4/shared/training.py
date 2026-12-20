from torch import nn
import torch


def compute_loss(logits, labels, pad_id):
    logits_flat = logits.reshape(-1, logits.size(-1))
    labels_flat = labels.reshape(-1)
    return nn.functional.cross_entropy(logits_flat, labels_flat, ignore_index=pad_id)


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
