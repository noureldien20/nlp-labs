import torch
from torch import nn


class Embedding(nn.Module):

    def __init__(self, vocab_size, hidden_size, max_sequence_length, pad_id):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_sequence_length, hidden_size)
        nn.init.normal_(self.token_embedding.weight, std=hidden_size ** -0.5)
        nn.init.normal_(self.position_embedding.weight, std=hidden_size ** -0.5)

    def forward(self, ids):
        tokens = self.token_embedding(ids)
        positions = self.position_embedding(torch.arange(ids.size(1), device=ids.device))
        return tokens + positions
