import matplotlib.pyplot as plt


def plot_losses(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_attention(weights, row_tokens, column_tokens, title, path, row_label="English (query)", column_label="French (key)"):
    """weights: (heads, rows, columns) of one layer. Draws one heatmap per head."""
    weights = weights.detach().cpu()
    size = 1.5 + 0.4 * len(column_tokens)
    figure, axes = plt.subplots(1, len(weights), figsize=(size * len(weights), 2.5 + 0.4 * len(row_tokens)),
                                squeeze=False, layout="constrained")
    for head, axis in enumerate(axes[0]):
        image = axis.imshow(weights[head], cmap="viridis", vmin=0, vmax=1)
        axis.set_xticks(range(len(column_tokens)), column_tokens, rotation=90)
        axis.set_yticks(range(len(row_tokens)), row_tokens)
        axis.set_xlabel(column_label)
        if len(weights) > 1:
            axis.set_title(f"Head {head + 1}")
    axes[0][0].set_ylabel(row_label)
    figure.colorbar(image, ax=axes, label="Attention Weight")
    figure.suptitle(title)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
