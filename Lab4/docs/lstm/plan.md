# Part 2: LSTM Seq2Seq Implementation Plan

Plan for implementing Part 2 of `Lab_3.pdf` (Bidirectional LSTM encoder + Unidirectional LSTM decoder with Additive Attention) using the same conventions as the Transformer in `Lab4`.

## Design Goals

- **Same conventions as Transformer**: matching folder layout, `config.py` dataclass, `encode` / `forward` interface, checkpoint format, BLEU evaluation, attention plots, and Kaggle push workflow.
- **Simple and readable**: plain PyTorch, no packing tricks, no teacher-forcing scheduling, no mixed precision, no branching wrappers that complicate the Transformer code.
- **Zero risk to Part 1**: leave all Transformer files working as-is; reuse shared helpers (`data.py`, `checkpoint.py`, `train.py` loss/loop helpers, `translate.py` text helpers, `evaluate.py` `bleu`, `visualize.py` plot helpers).
- **Kaggle-ready**: run training and experiments on Kaggle using the exact same `kaggle/push.py` workflow already configured.

## Requirements from `Lab_3.pdf` (Part 2)

- **Encoder**: Bidirectional `nn.LSTM` (2 directions concatenated → dimension `2 * h`).
- **Decoder initialization**: Learned linear projections from the encoder's final hidden state `h` and cell state `c` to the decoder's initial `(h, c)`.
- **Additive Attention (Bahdanau)**: scores each encoder hidden state against the decoder's current top-layer hidden state, masks padding tokens, normalizes with softmax, and computes the context vector.
- **Decoder step**: Unidirectional `nn.LSTM` taking `[prev_token_embedding; context_vector]` at each step.
- **Output layer**: Linear projection of `[decoder_hidden; context_vector; prev_token_embedding]` to target vocabulary logits.
- **Built-in LSTM allowed**: use `torch.nn.LSTM` directly.
- **Decoding & metrics**: greedy + beam search decoding, BLEU score on validation and test splits.
- **Visualization**: loss curve and additive attention heatmap.
- **Checkpoints**: save and load `lstm_best.pt` and `lstm_last.pt`.
- **Experiments**: start from the handout baseline and experiment with different values, justifying every choice.

### Handout Baseline Parameters

| Parameter | Baseline Value |
|---|---|
| `embed_size` ($d$) | `256` |
| `hidden_size` ($h$) | `512` |
| `encoder_bidirectional` | `True` |
| `num_layers` | `1` (or `2`) |
| `lstm_dropout` | `0.3` |
| `batch_size` | `32` |
| `learning_rate` | `1e-3` |
| `max_epochs` | `10` |
| `max_sequence_length` | `32` (shared with Part 1) |

## Target File Structure

Only new files are added (plus one 1-line edit to `kaggle/push.py` and adding `LSTMConfig` to `config.py`):

```text
Lab4/
├── config.py                    # add LSTMConfig dataclass
├── decode.py                    # add lstm_greedy_decode and lstm_beam_search
├── lstm/
│   ├── __init__.py              # empty (matches transformer/__init__.py)
│   ├── attention.py             # AdditiveAttention module
│   └── model.py                 # Encoder, Decoder, Seq2SeqLSTM
├── train_lstm.py                # reuses compute_loss, train_one_epoch, evaluate_loss
├── translate_lstm.py            # reuses normalize, ids_to_text, load_tokenizers
├── evaluate_lstm.py             # reuses bleu, load_split
├── visualize_lstm.py            # reuses plot_losses, plot_attention
├── experiments_lstm.py          # sequential hyperparameter search (matches experiments.py)
└── kaggle/
    ├── push.py                  # include lstm/**/*.py in zip bundle (1-line edit)
    └── kernels/
        ├── train-lstm/
        │   ├── kernel.py
        │   └── kernel-metadata.json
        └── experiments-lstm/
            ├── kernel.py
            └── kernel-metadata.json
```

> Keeping separate small `*_lstm.py` scripts avoids `if model == "lstm": ... else: ...` branching in the Transformer scripts. Every file stays ~30–70 lines and reads top to bottom.

## Step-by-Step Build Order

1. **Config (`config.py`)**
   - Add `LSTMConfig` dataclass with the handout's baseline fields plus the shared vocab/special-id fields filled by `load_data(config)`.
2. **Model (`lstm/`)**
   - Create `lstm/__init__.py`.
   - Create `lstm/attention.py` with `AdditiveAttention`.
   - Create `lstm/model.py` with `Encoder`, `Decoder`, and `Seq2SeqLSTM`.
   - Quick local sanity check on a single dummy batch (CPU) to verify shapes, mask behavior, and loss.
3. **Training (`train_lstm.py`)**
   - Reuse `load_data`, `save_checkpoint`, `train_one_epoch`, `evaluate_loss` from the existing modules.
   - Save `checkpoints/lstm_last.pt` and `checkpoints/lstm_best.pt`.
4. **Decoding (`decode.py`)**
   - Add `lstm_greedy_decode` and `lstm_beam_search` using `model.encode` and `model.decode_step`.
   - Leave Transformer's `greedy_decode` and `beam_search` untouched.
5. **Inference, Evaluation, Visualization**
   - `translate_lstm.py`: load `checkpoints/lstm_best.pt`, run `lstm_beam_search`, interactive `fr> / en>` prompt.
   - `evaluate_lstm.py`: validation/test BLEU for beam sizes `(1, 3, 5)`.
   - `visualize_lstm.py`: save `plots/lstm_losses.png` and `plots/lstm_attention.png` (same sentence as Transformer for side-by-side comparison).
6. **Experiments (`experiments_lstm.py`)**
   - Same one-change-at-a-time greedy search as `experiments.py`, writing `checkpoints/lstm_experiments.json`.
   - Run trials **sequentially** (not 4 parallel processes) because the baseline LSTM is much larger than the baseline Transformer and safer to run on one T4 GPU.
7. **Kaggle Integration**
   - Update `kaggle/push.py` to bundle `lstm/**/*.py`.
   - Add `kaggle/kernels/train-lstm/` and `kaggle/kernels/experiments-lstm/`.
   - Run `python Lab4/kaggle/push.py train-lstm --dry-run` first to verify the zip bundle contains every LSTM file.
   - Push `train-lstm` (fast baseline check), then `experiments-lstm`.
8. **Compare & Document**
   - Download `lstm_best.pt`, `lstm_last.pt`, and `lstm_experiments.json` into `Lab4/checkpoints/`.
   - Run `visualize_lstm.py` and `evaluate_lstm.py test` locally.
   - Fill in the `LSTM` row in `experiments.md`'s `## Test BLEU` table and record the LSTM experiment table.

## Proposed Experiment Steps

Start from the handout baseline (`embed_size=256, hidden_size=512, num_layers=1, lstm_dropout=0.3, batch_size=32, learning_rate=1e-3, max_epochs=10`):

1. `max_epochs = 20` (check if loss is still improving past epoch 10).
2. `num_layers = 2` (handout explicitly notes `1 (or 2)`).
3. `embed_size = 128` vs `512` (test smaller/larger embeddings).
4. `hidden_size = 256` (test smaller hidden size for speed/generalization).
5. `lstm_dropout = 0.1`, `0.2`, `0.5` (check overfitting vs. underfitting).
6. `learning_rate = 5e-4`, `3e-4` (smaller step sizes).
7. `batch_size = 64` (less noisy gradients, faster epochs).

Keep a change only if validation BLEU (beam size 5) improves, matching `experiments.py`.

## Kaggle Workflow

Because `kaggle/run_lab4.py` already executes `f"{MODE}.py"`, no changes to `run_lab4.py` are required to run `train_lstm.py` or `experiments_lstm.py`.

```powershell
# 1. Verify bundle locally without pushing
python kaggle/push.py train-lstm --dry-run

# 2. Run baseline LSTM training on Kaggle T4
python kaggle/push.py train-lstm

# 3. Run LSTM hyperparameter experiments on Kaggle T4
python kaggle/push.py experiments-lstm
```

After a Kaggle run completes, pull the outputs from the Kaggle kernel page (or via `kaggle kernels output mohamedelsayed10/nlp-lab4-train-lstm -p checkpoints/`).

## Definition of Done

- `lstm/attention.py` and `lstm/model.py` implement every Part 2 requirement with clear shapes commented on each tensor.
- `python train_lstm.py` works locally on CPU (for a 1-batch check) and trains end-to-end on Kaggle T4.
- `translate_lstm.py` translates French sentences interactively from `checkpoints/lstm_best.pt`.
- `evaluate_lstm.py validation` and `evaluate_lstm.py test` report BLEU for beam sizes 1, 3, and 5.
- `visualize_lstm.py` generates `plots/lstm_losses.png` and `plots/lstm_attention.png`.
- `experiments_lstm.py` produces `checkpoints/lstm_experiments.json` and updates `lstm_best.pt` / `lstm_last.pt`.
- No existing Transformer file behavior is changed.
