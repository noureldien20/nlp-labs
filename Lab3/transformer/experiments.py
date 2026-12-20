import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import torch

from shared.data import load_split
from shared.metrics import bleu
from transformer.config import TransformerConfig
from transformer.evaluate import translate_split
from transformer.train import CHECKPOINTS, train
from transformer.translate import load_model

# The handout's table, written out so it stays the starting point if config.py changes.
BASELINE = dict(hidden_size=32, intermediate_size=128, num_attention_heads=4, num_encoder_layers=3,
                num_decoder_layers=3, max_sequence_length=32, hidden_dropout_prob=0.1, batch_size=32,
                learning_rate=1e-3, max_epochs=10)

STEPS = [
    [dict(max_epochs=30)],
    [dict(hidden_size=d, intermediate_size=4 * d) for d in (64, 128, 256)],
    [dict(hidden_dropout_prob=p) for p in (0.2, 0.3)],
    [dict(learning_rate=lr) for lr in (3e-4, 5e-4)],
    [dict(num_encoder_layers=n, num_decoder_layers=n) for n in (2, 4)],
    [dict(num_attention_heads=h) for h in (2, 8)],
    [dict(batch_size=b) for b in (64, 128)],
]


def run_trial(number, config, change):
    """Train one configuration and score its best checkpoint on the validation split."""
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_device(number % torch.cuda.device_count())
    history = train(config, f"trial{number}")
    model, tokenizers, config = load_model(CHECKPOINTS / f"trial{number}_best.pt")
    score = bleu(*translate_split(model, load_split("validation"), tokenizers, config, beam_size=5))
    best_loss = min(history["val_loss"])
    return dict(run=number, change=change, parameters=sum(p.numel() for p in model.parameters()),
                best_epoch=history["val_loss"].index(best_loss) + 1, val_loss=best_loss, val_bleu=score,
                train_loss=history["train_loss"][history["val_loss"].index(best_loss)])


def search(baseline=BASELINE, steps=STEPS):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    best_config, best, results = TransformerConfig(**baseline), None, []
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for step in [[{}], *steps]:
            configs = [replace(best_config, **change) for change in step]
            first = len(results) + 1
            trials = [pool.submit(run_trial, first + i, c, step[i]) for i, c in enumerate(configs)]
            for config, trial in zip(configs, [t.result() for t in trials]):
                trial["kept"] = best is None or trial["val_bleu"] > best["val_bleu"]
                if trial["kept"]:
                    best, best_config = trial, config
                    for kind in ("best", "last"):
                        shutil.copy(CHECKPOINTS / f"trial{trial['run']}_{kind}.pt", CHECKPOINTS / f"transformer_{kind}.pt")
                for kind in ("best", "last"):
                    (CHECKPOINTS / f"trial{trial['run']}_{kind}.pt").unlink()
                results.append(trial)
                print("RESULT", trial, flush=True)
            (CHECKPOINTS / "experiments.json").write_text(json.dumps(results, indent=1))
    print("FINAL", best_config, flush=True)


if __name__ == "__main__":
    search()
