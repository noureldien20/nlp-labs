import torch

from lstm.decode import beam_search
from lstm.translate import BEST, load_model
from shared.checkpoint import load_checkpoint
from shared.config import PLOTS_DIR
from shared.plotting import plot_attention, plot_losses
from shared.text import normalize

PLOTS = PLOTS_DIR / "lstm"


@torch.no_grad()
def plot_sentence(model, french, tokenizers, config):
    """Translate one sentence, then plot the LSTM additive attention for that translation."""
    device = next(model.parameters()).device
    encoded = tokenizers[0].encode(normalize(french))
    src = torch.tensor([encoded.ids], device=device)
    src_mask = src == config.pad_id
    output = beam_search(model, src, src_mask, config.start_id, config.end_id, config.max_sequence_length, 5, 1.0)

    encoder_outputs, state = model.encode(src, src_mask)
    weights_list = []
    for token_id in output[:-1]:
        token = torch.tensor([token_id], device=device)
        _, state, attn_weights = model.decode_step(token, state, encoder_outputs, src_mask)
        weights_list.append(attn_weights[0])  # (S,)

    weights = torch.stack(weights_list, dim=0)  # (T, S)
    predicted = [tokenizers[1].id_to_token(i) for i in output[1:]]

    plot_attention(
        weights.unsqueeze(0),  # (1, T, S) to match plot_attention's (heads, rows, cols)
        predicted,
        encoded.tokens,
        "LSTM additive attention",
        PLOTS / "attention.png",
        "English word being predicted",
        "French",
    )
    print(french, "->", " ".join(predicted))


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    model, tokenizers, config = load_model()
    _, _, history = load_checkpoint(BEST.with_name("lstm_last.pt"), model)
    plot_losses(history, PLOTS / "losses.png")
    load_checkpoint(BEST, model)
    plot_sentence(model, "Je suis très content de te voir.", tokenizers, config)
