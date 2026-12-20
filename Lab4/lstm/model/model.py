import torch
from torch import nn

from lstm.model.attention import AdditiveAttention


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
        prev_emb = self.dropout(self.embedding(token_id))                         # (B, d)
        context, attn_weights = self.attention(h[-1], encoder_outputs, src_mask)  # (B, 2*h), (B, S)

        lstm_input = torch.cat([prev_emb, context], dim=-1).unsqueeze(1)          # (B, 1, d + 2*h)
        output, state = self.lstm(lstm_input, state)                              # (B, 1, h)
        output = output.squeeze(1)                                                # (B, h)

        combined = torch.cat([output, context, prev_emb], dim=-1)                 # (B, h + 2*h + d)
        logits = self.output_projection(self.dropout(combined))                   # (B, V_tgt)
        return logits, state, attn_weights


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
