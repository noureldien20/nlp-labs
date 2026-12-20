import re
import unicodedata


def normalize(text):
    """Write the text like the dataset: lowercase, no accents or apostrophes, spaced punctuation."""
    # The dataset drops "œ" altogether ("sœur" is written "s ur"), so the input must do the same.
    text = unicodedata.normalize("NFD", text.lower().replace("œ", " "))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"([.!?])", r" \1 ", text)
    text = re.sub(r"[^a-z.!?]+", " ", text)
    return text.strip()


def ids_to_text(ids, tokenizer, config):
    special = (config.pad_id, config.start_id, config.end_id)
    return "".join(tokenizer.id_to_token(i) for i in ids if i not in special).replace("▁", " ").strip()
