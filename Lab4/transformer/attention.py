import torch
from torch import nn


def padding_mask(mask):
    return mask.unsqueeze(1).unsqueeze(2)

def causal_mask(n, device=None):
    return torch.tril(torch.ones(n, n, dtype=torch.bool, device=device)).logical_not().unsqueeze(0).unsqueeze(0)

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, hidden_size)
        self.w_v = nn.Linear(hidden_size, hidden_size)
        self.w_o = nn.Linear(hidden_size, hidden_size)

    def forward(self, query, key_value, mask=None):
        B, q, d = query.shape
        k = key_value.size(1)
        Q = self.w_q(query)
        K = self.w_k(key_value)
        V = self.w_v(key_value)

        Q = Q.view(B, q, self.heads, self.head_dim).transpose(1, 2)
        K = K.view(B, k, self.heads, self.head_dim).transpose(1, 2)
        V = V.view(B, k, self.heads, self.head_dim).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        wi = nn.functional.softmax(scores, dim=-1)
        output = wi @ V
        output = output.transpose(1, 2).contiguous().view(B, q, d)
        output = self.w_o(output)

        return output, wi
