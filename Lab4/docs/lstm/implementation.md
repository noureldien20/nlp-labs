# Part 2: LSTM Seq2Seq Implementation Details

Exact, simple implementation specification for every file in Part 2. Every snippet is intentionally straightforward, readable, and consistent with the Transformer code in `Lab4`.

## Tensor Shape Notation

- `B`: batch size
- `S`: source sequence length (padded to longest in batch, max `max_sequence_length`)
- `T`: target sequence length (`decoder_input` / `labels` length)
- `d`: `embed_size`
- `h`: `hidden_size`
- `L`: `num_layers`
- `V_src`, `V_tgt`: French and English vocabulary sizes

Padding mask convention (same as `data.py`): `src_mask` is `(B, S)` boolean where `True` means **padding** (positions attention must ignore).

---

## 1. `config.py` (addition)

Add `LSTMConfig` right below `TransformerConfig`:

```python
@dataclass
class LSTMConfig:
    embed_size: int = 256
    hidden_size: int = 512
    encoder_bidirectional: bool = True
    num_layers: int = 1
    lstm_dropout: float = 0.3
    max_sequence_length: int = 32
    batch_size: int = 32
    learning_rate: float = 1e-3
    max_epochs: int = 10
    src_vocab_size: int | None = None
    tgt_vocab_size: int | None = None
    pad_id: int | None = None
    start_id: int | None = None
    end_id: int | None = None
```

`data.load_data(config)` already works unchanged because it only reads `max_sequence_length`, `batch_size`, and writes `src_vocab_size`, `tgt_vocab_size`, `pad_id`, `start_id`, `end_id`.

---

## 2. `lstm/__init__.py`

Empty file (matches `transformer/__init__.py`).

---

## 3. `lstm/attention.py`

Bahdanau (additive) attention:

$$\text{score}(s_t, h_i) = v^\top \tanh(W_s s_t + W_h h_i)$$

```python
import torch
from torch import nn


class AdditiveAttention(nn.Module):
    def __init__(self, encoder_size, decoder_size, attn_size):
        super().__init__()
        self.w_encoder = nn.Linear(encoder_size, attn_size)
        self.w_decoder = nn.Linear(decoder_size, attn_size)
        self.v = nn.Linear(attn_size, 1, bias=False)

    def forward(self, decoder_state, encoder_outputs, src_mask):
        # decoder_state:   (B, h)
        # encoder_outputs: (B, S, 2*h) if bidirectional else (B, S, h)
        # src_mask:        (B, S), True on padding tokens
        projected_enc = self.w_encoder(encoder_outputs)                 # (B, S, attn_size)
        projected_dec = self.w_decoder(decoder_state).unsqueeze(1)      # (B, 1, attn_size)
        scores = self.v(torch.tanh(projected_enc + projected_dec))      # (B, S, 1)
        scores = scores.squeeze(-1)                                     # (B, S)

        scores = scores.masked_fill(src_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)                         # (B, S)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs)      # (B, 1, encoder_size)
        return context.squeeze(1), weights                              # (B, encoder_size), (B, S)
```

Why this is clean:
- Every line maps directly to one equation.
- Reuses the exact `src_mask` (`True` = pad) and `masked_fill(..., float("-inf"))` convention from `transformer/attention.py`.

---

## 4. `lstm/model.py`

Three plain classes mirroring `transformer/model.py`: `Encoder`, `Decoder`, `Seq2SeqLSTM`.

### `Encoder`

```python
import torch
from torch import nn

from lstm.attention import AdditiveAttention


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bidirectional = config.encoder_bidirectional
        self.num_layers = config.num_layers
        self.hidden_size = config.hidden_size
        self.encoder_out_size = config.hidden_size * (2 if self.bidirectional else 1)

        self.embedding = nn.Embedding(config.src_vocab_size, config.embed_size, padding_idx=config.pad_id)
        self.dropout = nn.Dropout(config.lstm_dropout)
        lstm_dropout = config.lstm_dropout if config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=config.embed_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=self.bidirectional,
        )
        # Project concatenated forward+backward final states down to decoder hidden size.
        self.init_hidden = nn.Linear(self.encoder_out_size, config.hidden_size)
        self.init_cell = nn.Linear(self.encoder_out_size, config.hidden_size)

    def _combine_directions(self, state):
        # state: (L * num_directions, B, h) -> (L, B, encoder_out_size)
        if not self.bidirectional:
            return state
        forward = state[0::2]   # (L, B, h)
        backward = state[1::2]  # (L, B, h)
        return torch.cat([forward, backward], dim=-1)

    def forward(self, src):
        # src: (B, S)
        embedded = self.dropout(self.embedding(src))      # (B, S, d)
        outputs, (h_n, c_n) = self.lstm(embedded)         # outputs: (B, S, encoder_out_size)

        h_init = torch.tanh(self.init_hidden(self._combine_directions(h_n)))  # (L, B, h)
        c_init = torch.tanh(self.init_cell(self._combine_directions(c_n)))    # (L, B, h)
        return outputs, (h_init, c_init)
```

Simple trade-off note:
- We intentionally skip `pack_padded_sequence` / `pad_packed_sequence` to keep the code easy to read and review. Padding positions are masked out in `AdditiveAttention`.
- `lstm_dropout` is passed as `0.0` when `num_layers == 1` only because PyTorch emits a warning when `dropout > 0` on a single-layer LSTM.

### `Decoder`

```python
class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        encoder_out_size = config.hidden_size * (2 if config.encoder_bidirectional else 1)

        self.embedding = nn.Embedding(config.tgt_vocab_size, config.embed_size, padding_idx=config.pad_id)
        self.dropout = nn.Dropout(config.lstm_dropout)
        self.attention = AdditiveAttention(encoder_out_size, config.hidden_size, config.hidden_size)
        lstm_dropout = config.lstm_dropout if config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=config.embed_size + encoder_out_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        # Handout: combine decoder hidden state, context vector, and previous token embedding.
        combined_size = config.hidden_size + encoder_out_size + config.embed_size
        self.output_projection = nn.Linear(combined_size, config.tgt_vocab_size)

    def forward_step(self, token_id, state, encoder_outputs, src_mask):
        # token_id: (B,)
        # state:    (h, c), each (L, B, h)
        h, _ = state
        prev_emb = self.dropout(self.embedding(token_id))                     # (B, d)
        context, attn_weights = self.attention(h[-1], encoder_outputs, src_mask)  # (B, 2*h), (B, S)

        lstm_input = torch.cat([prev_emb, context], dim=-1).unsqueeze(1)      # (B, 1, d + 2*h)
        output, state = self.lstm(lstm_input, state)                          # (B, 1, h)
        output = output.squeeze(1)                                            # (B, h)

        combined = torch.cat([output, context, prev_emb], dim=-1)             # (B, h + 2*h + d)
        logits = self.output_projection(self.dropout(combined))               # (B, V_tgt)
        return logits, state, attn_weights
```

### `Seq2SeqLSTM`

```python
class Seq2SeqLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

    def encode(self, src, src_mask=None):
        return self.encoder(src)

    def decode_step(self, token_id, state, encoder_outputs, src_mask):
        return self.decoder.forward_step(token_id, state, encoder_outputs, src_mask)

    def forward(self, src, src_mask, decoder_input, tgt_mask=None):
        # Matches Transformer.forward signature so train.py's helpers work directly.
        encoder_outputs, state = self.encode(src, src_mask)
        logits_list = []
        for t in range(decoder_input.size(1)):
            logits, state, _ = self.decode_step(decoder_input[:, t], state, encoder_outputs, src_mask)
            logits_list.append(logits)
        return torch.stack(logits_list, dim=1)  # (B, T, V_tgt)
```

---

## 5. `decode.py` (additions)

Append two functions below the existing Transformer functions. Do not modify `greedy_decode` or `beam_search`.

```python
@torch.no_grad()
def lstm_greedy_decode(model, src, src_mask, start_id, end_id, max_len):
    encoder_outputs, state = model.encode(src, src_mask)
    token = torch.tensor([start_id], device=src.device)
    tokens = [start_id]
    for _ in range(max_len - 1):
        logits, state, _ = model.decode_step(token, state, encoder_outputs, src_mask)
        next_id = logits.argmax(dim=-1)
        tokens.append(next_id.item())
        if next_id.item() == end_id:
            break
        token = next_id
    return tokens


@torch.no_grad()
def lstm_beam_search(model, src, src_mask, start_id, end_id, max_len, beam_size, length_penalty):
    encoder_outputs, (h, c) = model.encode(src, src_mask)
    beams = [(0.0, [start_id], (h, c))]  # (log_prob_sum, token_ids, (h, c))
    finished = []

    def normalize(score, length):
        return score / ((5 + length) / 6) ** length_penalty

    for _ in range(max_len - 1):
        candidates = []
        for score, tokens, state in beams:
            token = torch.tensor([tokens[-1]], device=src.device)
            logits, next_state, _ = model.decode_step(token, state, encoder_outputs, src_mask)
            log_probs = torch.log_softmax(logits[0], dim=-1)
            top_scores, top_ids = torch.topk(log_probs, beam_size)
            for s, tid in zip(top_scores.tolist(), top_ids.tolist()):
                new_score = score + s
                new_tokens = tokens + [tid]
                if tid == end_id:
                    finished.append((normalize(new_score, len(new_tokens)), new_tokens))
                else:
                    candidates.append((new_score, new_tokens, next_state))
        if not candidates or len(finished) >= beam_size:
            break
        candidates.sort(key=lambda x: x[0], reverse=True)
        beams = candidates[:beam_size]

    if not finished:
        finished = [(normalize(s, len(t)), t) for s, t, _ in beams]
    return max(finished)[1]
```

Why this beam search is intentionally a plain Python loop over `beams`:
- Very easy to read, trace, and explain live during discussion.
- Avoids manual batch-indexing of `(h, c)` tensors of shape `(L, beam_size, h)`.
- `beam_size` is small (1, 3, or 5), so it is still plenty fast on GPU.

---

## 6. Training, Inference, Evaluation, Visualization Scripts

All four scripts mirror their Transformer counterparts and reuse existing helpers.

### `train_lstm.py`

Reuses `CHECKPOINTS`, `evaluate_loss`, `train_one_epoch` from `train.py`, `save_checkpoint` from `checkpoint.py`, and `load_data` from `data.py`.

```python
import torch

from checkpoint import save_checkpoint
from config import LSTMConfig
from data import load_data
from lstm.model import Seq2SeqLSTM
from train import CHECKPOINTS, evaluate_loss, train_one_epoch


def train(config, name="lstm", seed=42):
    torch.manual_seed(seed)
    loaders, _ = load_data(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Seq2SeqLSTM(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    CHECKPOINTS.mkdir(exist_ok=True)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(config.max_epochs):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, config.pad_id, device)
        val_loss = evaluate_loss(model, loaders["validation"], config.pad_id, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch + 1}/{config.max_epochs}, Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")

        save_checkpoint(CHECKPOINTS / f"{name}_last.pt", model, optimizer, epoch, config, history)
        if val_loss == min(history["val_loss"]):
            save_checkpoint(CHECKPOINTS / f"{name}_best.pt", model, optimizer, epoch, config, history)
    return history


if __name__ == "__main__":
    train(LSTMConfig())
```

### `translate_lstm.py`

Reuses `ids_to_text` and `normalize` from `translate.py`, `load_tokenizers` from `data.py`, and `lstm_beam_search` from `decode.py`.

- `BEST = Path(__file__).resolve().parent / "checkpoints" / "lstm_best.pt"`
- `load_model(path=BEST)` rebuilds `LSTMConfig(**torch.load(path, map_location="cpu")["config"])` and `Seq2SeqLSTM(config)`.
- `translate(model, french, tokenizers, config, beam_size=5, length_penalty=1.0)` calls `lstm_beam_search`.
- `main()` provides the same interactive `fr> / en>` loop.

### `evaluate_lstm.py`

Reuses `bleu` from `evaluate.py` and `load_split` from `data.py`.

- Runs `translate_split(model, pairs, tokenizers, config, beam_size)` for `beam_size in (1, 3, 5)`.
- Prints `{split} BLEU, beam size {beam_size}: {score:.4f}`.

### `visualize_lstm.py`

Reuses `plot_losses` and `plot_attention` from `visualize.py`.

- Plots `history` from `lstm_last.pt` to `plots/lstm_losses.png`.
- Loads `lstm_best.pt`, decodes `"Je suis très content de te voir."` with `lstm_beam_search`, then runs `model.decode_step` over `output[:-1]` to collect the `(T, S)` additive attention matrix.
- Calls `plot_attention(weights.unsqueeze(0), predicted, encoded.tokens, "LSTM additive attention", PLOTS / "lstm_attention.png", "English word being predicted", "French")`.
  - `.unsqueeze(0)` gives shape `(1, T, S)` so the existing `plot_attention` function works unchanged (it expects `(heads, rows, columns)`).

---

## 7. `experiments_lstm.py`

Same greedy one-change-at-a-time search as `experiments.py`, run **sequentially** to stay safely inside one T4 GPU's memory:

```python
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
```

- Uses `train(config, f"lstm_trial{number}")` and scores `lstm_trial{number}_best.pt` on `validation` with `beam_size=5`.
- Copies the winning trial to `checkpoints/lstm_best.pt` and `checkpoints/lstm_last.pt`, deletes temporary trial checkpoints.
- Writes `checkpoints/lstm_experiments.json` after every step so partial progress is saved if a Kaggle session stops early.

---

## 8. Kaggle Changes

### Edit `kaggle/push.py` (1 line)

In `bundle()`, include `lstm/**/*.py`:

```python
files = [*LAB.glob("*.py"), *LAB.glob("transformer/**/*.py"), *LAB.glob("lstm/**/*.py"), HERE / "run_lab4.py"]
```

### Add `kaggle/kernels/train-lstm/`

`kernel.py`: exact copy of `kaggle/kernels/train/kernel.py` with:
```python
os.environ["LAB4_MODE"] = "train_lstm"
```

`kernel-metadata.json`: exact copy of `kaggle/kernels/train/kernel-metadata.json` with:
```json
{
  "id": "mohamedelsayed10/nlp-lab4-train-lstm",
  "title": "nlp-lab4-train-lstm",
  "code_file": "kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
```

### Add `kaggle/kernels/experiments-lstm/`

`kernel.py`: exact copy with:
```python
os.environ["LAB4_MODE"] = "experiments_lstm"
```

`kernel-metadata.json`: exact copy with `"id": "mohamedelsayed10/nlp-lab4-experiments-lstm"` and `"title": "nlp-lab4-experiments-lstm"`.

`kaggle/run_lab4.py` needs **no changes** because it already executes `f"{MODE}.py"`.

---

## 9. Quick Verification Checklist (Before Pushing to Kaggle)

1. Run a 1-batch CPU forward/backward check on `Seq2SeqLSTM(LSTMConfig(embed_size=16, hidden_size=32))` to confirm shapes and non-NaN loss.
2. Verify `AdditiveAttention` gives weight `0.0` on all positions where `src_mask == True`.
3. Verify `lstm_greedy_decode` and `lstm_beam_search` return valid token id lists starting with `start_id` and ending with `end_id` (or `max_len`).
4. Run `python kaggle/push.py train-lstm --dry-run` and confirm `lstm/__init__.py`, `lstm/attention.py`, `lstm/model.py`, `train_lstm.py`, `translate_lstm.py`, `evaluate_lstm.py`, `visualize_lstm.py`, `experiments_lstm.py` are all printed in the bundle list.
