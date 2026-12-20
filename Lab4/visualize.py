from pathlib import Path

import matplotlib.pyplot as plt
import torch

from checkpoint import load_checkpoint
from decode import beam_search
from translate import BEST, load_model, normalize

PLOTS = Path(__file__).resolve().parent / "plots"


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


@torch.no_grad()
def plot_sentence(model, french, tokenizers, config):
    """Translate one sentence, then plot the last layer's attention for that translation."""
    device = next(model.parameters()).device
    encoded = tokenizers[0].encode(normalize(french))
    src = torch.tensor([encoded.ids], device=device)
    src_mask = src == config.pad_id
    output = beam_search(model, src, src_mask, config.start_id, config.end_id, config.max_sequence_length, 5, 1.0)

    # Row t is the step that predicted output[t + 1], so cross-attention rows carry the predicted word.
    encoder_output, encoder_weights = model.encode(src, src_mask)
    _, self_weights, cross_weights = model.decode(torch.tensor([output[:-1]], device=device), encoder_output, src_mask)
    inputs = [tokenizers[1].id_to_token(i) for i in output[:-1]]
    predicted = [tokenizers[1].id_to_token(i) for i in output[1:]]

    plot_attention(cross_weights[-1][0], predicted, encoded.tokens, "Cross-attention, last decoder layer",
                   PLOTS / "cross_attention.png", "English word being predicted", "French")
    plot_attention(cross_weights[-1][0].mean(0, keepdim=True), predicted, encoded.tokens,
                   "Cross-attention, average of heads", PLOTS / "cross_attention_mean.png",
                   "English word being predicted", "French")
    plot_attention(self_weights[-1][0], inputs, inputs, "Decoder self-attention, last layer",
                   PLOTS / "decoder_self_attention.png", "English", "English")
    plot_attention(encoder_weights[-1][0], encoded.tokens, encoded.tokens, "Encoder self-attention, last layer",
                   PLOTS / "encoder_self_attention.png", "French", "French")
    print(french, "->", " ".join(predicted))


if __name__ == "__main__":
    PLOTS.mkdir(exist_ok=True)
    model, tokenizers, config = load_model()
    _, _, history = load_checkpoint(BEST.with_name("transformer_last.pt"), model)
    plot_losses(history, PLOTS / "losses.png")
    load_checkpoint(BEST, model)
    plot_sentence(model, "Je suis très content de te voir.", tokenizers, config)
