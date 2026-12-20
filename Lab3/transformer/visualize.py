import torch

from shared.checkpoint import load_checkpoint
from shared.config import PLOTS_DIR
from shared.plotting import plot_attention, plot_losses
from shared.text import normalize
from transformer.decode import beam_search
from transformer.translate import BEST, load_model

PLOTS = PLOTS_DIR / "transformer"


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
    PLOTS.mkdir(parents=True, exist_ok=True)
    model, tokenizers, config = load_model()
    _, _, history = load_checkpoint(BEST.with_name("transformer_last.pt"), model)
    plot_losses(history, PLOTS / "losses.png")
    load_checkpoint(BEST, model)
    plot_sentence(model, "Je suis très content de te voir.", tokenizers, config)
