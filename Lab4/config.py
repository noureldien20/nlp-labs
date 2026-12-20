from dataclasses import dataclass


@dataclass
class TransformerConfig:
    hidden_size: int = 128
    intermediate_size: int = 128 * 4
    num_attention_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    max_sequence_length: int = 32
    hidden_dropout_prob: float = 0.1
    batch_size: int = 64
    learning_rate: float = 5e-4
    max_epochs: int = 30
    src_vocab_size: int | None = None
    tgt_vocab_size: int | None = None
    pad_id: int | None = None
    start_id: int | None = None
    end_id: int | None = None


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
