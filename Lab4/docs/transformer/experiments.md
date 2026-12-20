# Experiments

`experiments.py` starts from the handout's baseline and changes one kind of setting at a time. Each run
includes all the changes kept before it. A change is kept only if validation BLEU improves.
The test split is not used.

- Each run is scored with its best checkpoint (lowest validation loss) and beam size 5.
- BLEU is on a 0-1 scale. All runs use seed 42.

| Run | What changed | Why I tried it | Parameters | Best epoch | Train loss | Val loss | Val BLEU | Kept |
|---|---|---|---|---|---|---|---|---|
| 1 | baseline | Handout values | 299,136 | 10 | 1.031 | 1.478 | 0.450 | yes |
| 2 | max_epochs = 30 | Baseline loss was still falling at epoch 10 | 299,136 | 14 | 0.707 | 1.420 | 0.498 | yes |
| 3 | hidden_size = 64, intermediate_size = 256 | Baseline has few parameters; a wider model can store more | 767,104 | 7 | 0.695 | 1.248 | 0.515 | yes |
| 4 | hidden_size = 128, intermediate_size = 512 | Same | 2,219,136 | 6 | 0.441 | 1.161 | 0.572 | yes |
| 5 | hidden_size = 256, intermediate_size = 1024 | Same | 7,187,584 | 7 | 0.370 | 1.159 | 0.555 | no |
| 6 | hidden_dropout_prob = 0.2 | Train loss is far below validation loss (overfitting) | 2,219,136 | 6 | 0.553 | 1.146 | 0.558 | no |
| 7 | hidden_dropout_prob = 0.3 | Same, stronger | 2,219,136 | 6 | 0.664 | 1.143 | 0.544 | no |
| 8 | learning_rate = 0.0003 | Validation loss is best after only 6 epochs; try smaller steps | 2,219,136 | 10 | 0.448 | 1.188 | 0.559 | no |
| 9 | learning_rate = 0.0005 | Same | 2,219,136 | 8 | 0.373 | 1.176 | 0.578 | yes |
| 10 | layers = 2 + 2 | Is the depth needed? | 1,756,288 | 8 | 0.446 | 1.179 | 0.566 | no |
| 11 | layers = 4 + 4 | Does more depth help? | 2,681,984 | 8 | 0.354 | 1.143 | 0.566 | no |
| 12 | num_attention_heads = 2 | Fewer, larger heads | 2,219,136 | 8 | 0.406 | 1.155 | 0.562 | no |
| 13 | num_attention_heads = 8 | More, smaller heads | 2,219,136 | 8 | 0.355 | 1.161 | 0.571 | no |
| 14 | batch_size = 64 | Less noisy gradients | 2,219,136 | 11 | 0.304 | 1.158 | 0.582 | yes |
| 15 | batch_size = 128 | Same, larger | 2,219,136 | 14 | 0.359 | 1.181 | 0.580 | no |

## Final configuration and why

| Setting | Baseline | Final | Reason |
|---|---|---|---|
| max_epochs | 10 | 30 | The baseline was still improving at epoch 10. The best checkpoint is saved, so later epochs do no harm. |
| hidden_size | 32 | 128 | The largest gain: BLEU 0.498 to 0.572. 256 has 3 times the parameters and did not score higher. |
| intermediate_size | 128 | 512 | Kept at 4 x hidden_size, as in the baseline. |
| learning_rate | 0.001 | 0.0005 | Small gain (0.572 to 0.578). |
| batch_size | 32 | 64 | Small gain (0.578 to 0.582). |
| dropout, layers, heads | 0.1, 3 + 3, 4 | same | No other value tried gave a higher BLEU. |

## Limits

- Each setting was trained once. Small differences, such as the learning rate, batch size and number of
  heads, may be chance. The gains from more epochs and a larger hidden size are much bigger.
- The final model overfits: its validation loss is lowest at epoch 11, then rises while the training loss
  keeps falling. Saving the best checkpoint handles this.
- The lowest loss is not always the highest BLEU: dropout 0.3 had a lower loss than 0.1 but a lower BLEU.

## Beam size (final model, validation)

| Beam size | BLEU |
|---|---|
| 1 (greedy) | 0.564 |
| 3 | 0.578 |
| 5 | 0.582 |

## Test BLEU

Both final models were retrained on a Colab T4 (seed 42) and scored once on the test split, after all
settings had been chosen on validation. The Transformer reproduced its validation BLEU above.

| Model | Greedy | Beam search (size 3) | Beam search (size 5) |
|---|---|---|---|
| Transformer | 0.539 | 0.566 | 0.566 |
| LSTM | 0.562 | 0.585 | 0.590 |
