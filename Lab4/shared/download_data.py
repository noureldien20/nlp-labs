"""Download the dataset and tokenizers from the handout's Google Drive folder into Lab4/data.

    pip install gdown
    python download_data.py            # does nothing if the data is already there
    python download_data.py --force    # download again
"""
import argparse
from pathlib import Path

URL = "https://drive.google.com/drive/folders/1DUIB2dSLI2sNieaIqi54biB27IUUbFBh"
DATA = Path(__file__).resolve().parent.parent / "data"
EXPECTED = [
    "parallel_en_fr_corpus/dataset_dict.json",
    *(f"parallel_en_fr_corpus/{split}/{name}"
      for split in ("train", "validation", "test")
      for name in ("dataset.arrow", "dataset_info.json", "state.json")),
    *(f"tokenizer_{lang}/{name}"
      for lang in ("en", "fr")
      for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")),
]


def missing():
    return [f for f in EXPECTED if not (DATA / f).is_file()]


def download(force=False):
    if not force and not missing():
        print("data already downloaded:", DATA)
        return
    import gdown
    gdown.download_folder(URL, output=str(DATA), quiet=True)
    if missing():
        raise RuntimeError(f"download incomplete, missing: {missing()}")
    print("data ready:", DATA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the Lab 4 data.")
    parser.add_argument("--force", action="store_true", help="download even if the data exists")
    download(parser.parse_args().force)
