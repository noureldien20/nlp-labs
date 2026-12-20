import re
import unicodedata
from pathlib import Path

import torch

from checkpoint import load_checkpoint
from config import TransformerConfig
from data import load_tokenizers
from decode import beam_search
from transformer.model import Transformer

BEST = Path(__file__).resolve().parent / "checkpoints" / "transformer_best.pt"


def load_model(path=BEST):
    """Rebuild the model with the config it was trained with."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = TransformerConfig(**torch.load(path, map_location="cpu")["config"])
    model = Transformer(config).to(device)
    load_checkpoint(path, model, device=device)
    model.eval()
    tokenizers = load_tokenizers()
    tokenizers[0].enable_truncation(config.max_sequence_length)
    return model, tokenizers, config


def normalize(text):
    """Write the text like the dataset: lowercase, no accents or apostrophes, spaced punctuation."""
    text = unicodedata.normalize("NFD", text.lower().replace("œ", "oe"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"([.!?])", r" \1 ", text)
    text = re.sub(r"[^a-z.!?]+", " ", text)
    return text.strip()


def ids_to_text(ids, tokenizer, config):
    special = (config.pad_id, config.start_id, config.end_id)
    return "".join(tokenizer.id_to_token(i) for i in ids if i not in special).replace("▁", " ").strip()


def translate(model, french, tokenizers, config, beam_size=5, length_penalty=1.0):
    device = next(model.parameters()).device
    src = torch.tensor([tokenizers[0].encode(french).ids], device=device)
    ids = beam_search(model, src, src == config.pad_id, config.start_id, config.end_id,
                      config.max_sequence_length, beam_size, length_penalty)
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
