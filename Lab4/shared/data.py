from functools import partial
from pathlib import Path

import torch
from datasets import load_from_disk
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from shared.config import DATA_DIR

DATA = DATA_DIR


def load_tokenizers(path=DATA):
    """Return (french_tokenizer, english_tokenizer)."""
    return tuple(Tokenizer.from_file(str(Path(path) / f"tokenizer_{lang}" / "tokenizer.json"))
                 for lang in ("fr", "en"))


def load_split(split, path=DATA):
    """Return the list of (french, english) pairs of "train", "validation" or "test"."""
    rows = load_from_disk(str(Path(path) / "parallel_en_fr_corpus"))[split]
    # 1,179 French training sentences contain leftover BPE markers ("chanc@@ eux"); the other splits have none.
    french = [text.replace("@@ ", "") for text in rows["text_fr"]]
    return list(zip(french, rows["text_en"]))


class TranslationDataset(Dataset):
    """One item = (french ids, english ids). The tokenizers add <s> and </s> themselves."""

    def __init__(self, pairs, tokenizers, max_sequence_length):
        french, english = zip(*pairs)
        self.src = self.encode(tokenizers[0], french, max_sequence_length)
        self.tgt = self.encode(tokenizers[1], english, max_sequence_length)

    @staticmethod
    def encode(tokenizer, texts, max_length):
        tokenizer.enable_truncation(max_length)  # counts <s> and </s>, and keeps both
        return [torch.tensor(e.ids) for e in tokenizer.encode_batch(list(texts))]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def collate(batch, pad_id):
    """Pad a list of items. Masks are True on PADDING, the positions attention must hide."""
    src, tgt = (pad_sequence(list(x), batch_first=True, padding_value=pad_id) for x in zip(*batch))
    decoder_input, labels = tgt[:, :-1], tgt[:, 1:]
    return {
        "src": src,                                # (B, S)
        "src_mask": src == pad_id,                 # (B, S)
        "decoder_input": decoder_input,            # (B, T)
        "tgt_mask": decoder_input == pad_id,       # (B, T)
        "labels": labels,                          # (B, T)
    }


def make_loader(dataset, batch_size, shuffle, pad_id):
    return DataLoader(dataset, batch_size, shuffle=shuffle, collate_fn=partial(collate, pad_id=pad_id))


def load_data(config):
    """Fill the vocab sizes and special ids of `config`; return (loaders by split, tokenizers)."""
    tokenizers = load_tokenizers()
    fr, en = tokenizers
    config.src_vocab_size, config.tgt_vocab_size = fr.get_vocab_size(), en.get_vocab_size()
    config.pad_id, config.start_id, config.end_id = (en.token_to_id(t) for t in ("<pad>", "<s>", "</s>"))
    assert fr.token_to_id("<pad>") == config.pad_id, "the two tokenizers must share the pad id"

    loaders = {}
    for split in ("train", "validation", "test"):
        dataset = TranslationDataset(load_split(split), tokenizers, config.max_sequence_length)
        loaders[split] = make_loader(dataset, config.batch_size, split == "train", config.pad_id)
    return loaders, tokenizers


if __name__ == "__main__":
    from transformer.config import TransformerConfig

    config = TransformerConfig()
    loaders, (fr, en) = load_data(config)
    print(config)
    for split, loader in loaders.items():
        print(f"{split}: {len(loader.dataset)} pairs, {len(loader)} batches")
    batch = next(iter(loaders["train"]))
    for name, x in batch.items():
        print(f"{name:>14} {tuple(x.shape)} {x[0].tolist()}")
    print("french :", fr.decode(batch["src"][0].tolist()))
    print("english:", en.decode(batch["labels"][0].tolist()))
