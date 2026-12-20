from torch import nn
from transformer.model.attention import causal_mask, padding_mask
from transformer.model.embedding import Embedding
from transformer.model.layers import DecoderLayer, EncoderLayer


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = Embedding(config.src_vocab_size, config.hidden_size, config.max_sequence_length, config.pad_id)
        self.blocks = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_encoder_layers)])

    def forward(self, src, src_mask):
        src_mask = padding_mask(src_mask)
        encoder_output = self.embedding(src)
        attn_weights_list = []
        for block in self.blocks:
            encoder_output, attn_weights = block(encoder_output, src_mask)
            attn_weights_list.append(attn_weights)
        return encoder_output, attn_weights_list


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = Embedding(config.tgt_vocab_size, config.hidden_size, config.max_sequence_length, config.pad_id)
        self.blocks = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_decoder_layers)])

    def forward(self, decoder_input, encoder_output, tgt_mask, src_mask):
        src_mask = padding_mask(src_mask)
        self_mask = causal_mask(decoder_input.size(1), decoder_input.device)
        if tgt_mask is not None:
            self_mask = self_mask | padding_mask(tgt_mask)
        decoder_output = self.embedding(decoder_input)
        self_weights_list = []
        cross_weights_list = []
        for block in self.blocks:
            decoder_output, self_weight, cross_weight = block(decoder_output, encoder_output, self_mask, src_mask)
            self_weights_list.append(self_weight)
            cross_weights_list.append(cross_weight)
        return decoder_output, self_weights_list, cross_weights_list


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.output_projection = nn.Linear(config.hidden_size, config.tgt_vocab_size)
        self.output_projection.weight = self.decoder.embedding.token_embedding.weight

    def encode(self, src, src_mask):
        return self.encoder(src, src_mask)

    def decode(self, decoder_input, encoder_output, src_mask, tgt_mask=None):
        decoder_output, self_weights, cross_weights = self.decoder(decoder_input, encoder_output, tgt_mask, src_mask)
        return self.output_projection(decoder_output), self_weights, cross_weights

    def forward(self, src, src_mask, decoder_input, tgt_mask):
        encoder_output, _ = self.encode(src, src_mask)
        logits, _, _ = self.decode(decoder_input, encoder_output, src_mask, tgt_mask)
        return logits
