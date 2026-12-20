# LSTM Experiments

`experiments_lstm.py` starts from the handout's Part 2 baseline and changes one kind of setting at a time.
Each run includes all the changes kept before it. A change is kept only if validation BLEU improves.
The test split is not used.

- Each run is scored with its best checkpoint (lowest validation loss) and beam size 5.
- BLEU is on a 0–1 scale. All runs use seed 42.
- Raw results: `checkpoints/lstm_experiments.json` (executed on Kaggle Tesla T4, ~25 minutes total).

| Run | What changed | Why I tried it | Parameters | Best epoch | Train loss | Val loss | Val BLEU | Kept |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | baseline | Handout values | 16,041,600 | 4 | 0.504 | 1.118 | 0.544 | yes |
| 2 | max_epochs = 20 | Check if more epochs help beyond 10 | 16,041,600 | 4 | 0.504 | 1.118 | 0.544 | no |
| 3 | num_layers = 2 | Handout suggests `1 (or 2)` | 24,442,496 | 5 | 0.505 | 1.210 | 0.543 | no |
| 4 | embed_size = 128 | Test smaller token embeddings | 14,026,368 | 7 | 0.302 | 1.145 | 0.566 | yes |
| 5 | embed_size = 512 | Test larger token embeddings | 20,072,064 | 4 | 0.398 | 1.086 | 0.571 | yes |
| 6 | hidden_size = 256 | Reduce recurrent capacity to curb overfitting | 10,725,760 | 7 | 0.275 | 1.136 | 0.578 | yes |
| 7 | lstm_dropout = 0.1 | Lighter dropout with smaller hidden size | 10,725,760 | 8 | 0.112 | 1.196 | 0.594 | yes |
| 8 | lstm_dropout = 0.2 | Intermediate dropout | 10,725,760 | 7 | 0.196 | 1.165 | 0.568 | no |
| 9 | lstm_dropout = 0.5 | Stronger dropout against overfitting | 10,725,760 | 8 | 0.633 | 1.176 | 0.541 | no |
| 10 | learning_rate = 0.0005 | Try smaller Adam step size | 10,725,760 | 10 | 0.179 | 1.237 | 0.548 | no |
| 11 | learning_rate = 0.0003 | Even smaller step size | 10,725,760 | 10 | 0.384 | 1.276 | 0.508 | no |
| 12 | batch_size = 64 | Less noisy gradients | 10,725,760 | 8 | 0.184 | 1.230 | 0.552 | no |

## Final configuration and why

| Setting | Baseline | Final | Reason |
|---|---|---|---|
| `embed_size` | 256 | 512 | Gave the lowest validation loss overall (1.086) and raised BLEU from 0.544 to 0.571. |
| `hidden_size` | 512 | 256 | Almost cut total parameters in half (20.1M → 10.7M) while raising BLEU from 0.571 to 0.578. |
| `lstm_dropout` | 0.3 | 0.1 | Largest single jump in the tuned setup (0.578 → 0.594). Stronger dropout (0.5) hurt BLEU. |
| `encoder_bidirectional` | True | True | Required by Part 2. |
| `num_layers` | 1 | 1 | 2 layers added 8.4M parameters, raised val loss (1.118 → 1.210), and did not improve BLEU. |
| `learning_rate` | 0.001 | 0.001 | Lower rates (0.0005, 0.0003) converged slower and scored worse within 10 epochs. |
| `batch_size` | 32 | 32 | `batch_size = 64` lowered BLEU from 0.594 to 0.552. |
| `max_epochs` | 10 | 10 | Best epoch was already epoch 4 for baseline (identical result with `max_epochs = 20`) and epoch 8 for final. |

## Comparison with Transformer (Validation, Beam Size 5)

| Model | Final Parameters | Best Val Loss | Best Val BLEU |
|---|---:|---:|---:|
| Transformer (Part 1, `experiments.md`) | 2,219,136 | 1.158 | 0.582 |
| **LSTM + Additive Attention (Part 2)** | **10,725,760** | **1.196** | **0.597** |

The LSTM figure here is with the corrected beam search (see below). The run table above was scored with
the earlier search, which gave 0.594 for the same settings.

> Note: Run 5 (`embed_size=512, hidden_size=512, dropout=0.3`) achieved the lowest validation loss of all runs (`1.086`), while Run 7 (`embed_size=512, hidden_size=256, dropout=0.1`) achieved the highest validation BLEU (`0.594`).

## Limits

- Each setting was trained once with seed 42, so small differences between runs may be noise.
- Lowest validation loss does not always match highest validation BLEU (seen across dropout values: `0.1` had higher val loss than `0.2` and `0.5`, yet substantially higher BLEU).
- In `experiments_lstm.py`, lowering `learning_rate` to `0.0005` / `0.0003` peaked at epoch 10, meaning those two runs were still training when stopped.
- The LSTM model has ~4.8× more parameters than the final Transformer (`10.7M` vs `2.2M`).

## Final model: beam size and test BLEU

Retrained on a Colab T4 (seed 42) with the final configuration, now the default in `lstm/config.py`.
The best epoch (8) and its train and validation losses (0.112, 1.196) match run 7.

| Decoding | Validation BLEU | Test BLEU |
|---|---:|---:|
| Greedy (beam size 1) | 0.574 | 0.562 |
| Beam size 3 | 0.596 | 0.585 |
| Beam size 5 | 0.597 | 0.590 |

**Beam search correction.** The earlier search counted every `</s>` among each beam's top words as a
finished translation, however unlikely, and so could stop too early. It now ranks the extensions of all
beams together and keeps only the best ones, as the Transformer's search does. The run table above was
not rerun with the corrected search.
