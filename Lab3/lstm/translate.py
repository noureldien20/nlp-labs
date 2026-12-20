import torch

from lstm.config import LSTMConfig
from lstm.decode import beam_search
from lstm.model.model import Seq2SeqLSTM
from shared.checkpoint import load_checkpoint
from shared.config import CHECKPOINTS_DIR
from shared.data import load_tokenizers
from shared.text import ids_to_text, normalize

BEST = CHECKPOINTS_DIR / "lstm" / "lstm_best.pt"


def load_model(path=BEST):
    """Rebuild the LSTM model with the config it was trained with."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = LSTMConfig(**torch.load(path, map_location="cpu")["config"])
    model = Seq2SeqLSTM(config).to(device)
    load_checkpoint(path, model, device=device)
    model.eval()
    tokenizers = load_tokenizers()
    tokenizers[0].enable_truncation(config.max_sequence_length)
    return model, tokenizers, config


def translate(model, french, tokenizers, config, beam_size=5, length_penalty=1.0):
    device = next(model.parameters()).device
    src = torch.tensor([tokenizers[0].encode(french).ids], device=device)
    ids = beam_search(
        model,
        src,
        src == config.pad_id,
        config.start_id,
        config.end_id,
        config.max_sequence_length,
        beam_size,
        length_penalty,
    )
    return ids_to_text(ids, tokenizers[1], config)


def main():
    model, tokenizers, config = load_model()
    print("Type a French sentence (empty line to quit).")
    while True:
        french = normalize(input("fr> "))
        if not french:
            break
        print("en>", translate(model, french, tokenizers, config))


if __name__ == "__main__":
    main()
