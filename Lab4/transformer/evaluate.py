import sys

from shared.data import load_split
from shared.metrics import bleu
from transformer.translate import load_model, translate


def translate_split(model, pairs, tokenizers, config, beam_size):
    hypotheses = [translate(model, french, tokenizers, config, beam_size) for french, _ in pairs]
    references = [english for _, english in pairs]
    return hypotheses, references


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "validation"
    model, tokenizers, config = load_model()
    pairs = load_split(split)
    for beam_size in (1, 3, 5):
        hypotheses, references = translate_split(model, pairs, tokenizers, config, beam_size)
        print(f"{split} BLEU, beam size {beam_size}: {bleu(hypotheses, references):.4f}")
