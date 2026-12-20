import json
import shutil
from dataclasses import replace

from lstm.config import LSTMConfig
from lstm.evaluate import translate_split
from lstm.train import CHECKPOINTS, train
from lstm.translate import load_model
from shared.data import load_split
from shared.metrics import bleu

# The handout's table, written out so it stays the starting point if config.py changes.
BASELINE = dict(
    embed_size=256,
    hidden_size=512,
    encoder_bidirectional=True,
    num_layers=1,
    lstm_dropout=0.3,
    max_sequence_length=32,
    batch_size=32,
    learning_rate=1e-3,
    max_epochs=10,
)

STEPS = [
    [dict(max_epochs=20)],
    [dict(num_layers=2)],
    [dict(embed_size=d) for d in (128, 512)],
    [dict(hidden_size=256)],
    [dict(lstm_dropout=p) for p in (0.1, 0.2, 0.5)],
    [dict(learning_rate=lr) for lr in (5e-4, 3e-4)],
    [dict(batch_size=64)],
]


def run_trial(number, config, change):
    """Train one configuration and score its best checkpoint on the validation split."""
    history = train(config, f"lstm_trial{number}")
    model, tokenizers, config = load_model(CHECKPOINTS / f"lstm_trial{number}_best.pt")
    score = bleu(*translate_split(model, load_split("validation"), tokenizers, config, beam_size=5))
    best_loss = min(history["val_loss"])
    best_epoch = history["val_loss"].index(best_loss) + 1
    return dict(
        run=number,
        change=change,
        parameters=sum(p.numel() for p in model.parameters()),
        best_epoch=best_epoch,
        train_loss=history["train_loss"][best_epoch - 1],
        val_loss=best_loss,
        val_bleu=score,
    )


def search(baseline=BASELINE, steps=STEPS):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    best_config, best, results = LSTMConfig(**baseline), None, []
    for step in [[{}], *steps]:
        for change in step:
            number = len(results) + 1
            config = replace(best_config, **change)
            trial = run_trial(number, config, change)
            trial["kept"] = best is None or trial["val_bleu"] > best["val_bleu"]
            if trial["kept"]:
                best, best_config = trial, config
                for kind in ("best", "last"):
                    shutil.copy(
                        CHECKPOINTS / f"lstm_trial{number}_{kind}.pt",
                        CHECKPOINTS / f"lstm_{kind}.pt",
                    )
            for kind in ("best", "last"):
                (CHECKPOINTS / f"lstm_trial{number}_{kind}.pt").unlink()
            results.append(trial)
            print("RESULT", trial, flush=True)
            (CHECKPOINTS / "lstm_experiments.json").write_text(json.dumps(results, indent=1))
    print("FINAL", best_config, flush=True)


if __name__ == "__main__":
    search()
