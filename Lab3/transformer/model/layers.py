from torch import nn
from transformer.model.attention import MultiHeadAttention


class FeedForward(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, intermediate_size)
        self.linear2 = nn.Linear(intermediate_size, hidden_size)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
        self.feed_forward = FeedForward(config.hidden_size, config.intermediate_size)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.dropout = config.hidden_dropout_prob

    def forward(self, x, src_mask):
        attn_output, attn_weights = self.self_attn(x, x, mask=src_mask)
        attn_output = nn.functional.dropout(attn_output, p=self.dropout, training=self.training)
        x = self.norm1(x + attn_output)
        final_output = self.feed_forward(x)
        final_output = nn.functional.dropout(final_output, p=self.dropout, training=self.training)
        x = self.norm2(x + final_output)
        return x, attn_weights


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
        self.cross_attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
        self.feed_forward = FeedForward(config.hidden_size, config.intermediate_size)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.norm3 = nn.LayerNorm(config.hidden_size)
        self.dropout = config.hidden_dropout_prob

    def forward(self, x, encoder_output, tgt_mask, src_mask):
        attn_output, self_weights = self.self_attn(x, x, mask=tgt_mask)
        attn_output = nn.functional.dropout(attn_output, p=self.dropout, training=self.training)
        x = self.norm1(x + attn_output)
        cross_attn_output, cross_weights = self.cross_attn(x, encoder_output, mask=src_mask)
        cross_attn_output = nn.functional.dropout(cross_attn_output, p=self.dropout, training=self.training)
        x = self.norm2(x + cross_attn_output)
        final_output = self.feed_forward(x)
        final_output = nn.functional.dropout(final_output, p=self.dropout, training=self.training)
        x = self.norm3(x + final_output)
        return x, self_weights, cross_weights
