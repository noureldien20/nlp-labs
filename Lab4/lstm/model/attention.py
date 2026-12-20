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
