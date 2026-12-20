import torch
def save_checkpoint(path, model, optimizer, epoch, config, history):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "config": config.__dict__,
        "history": history,
    }
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    epoch = state["epoch"]
    config = state["config"]
    history = state["history"]
    return epoch, config, history
