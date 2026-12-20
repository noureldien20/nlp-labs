from dataclasses import dataclass


@dataclass
class LSTMConfig:
    embed_size: int = 512
    hidden_size: int = 256
    encoder_bidirectional: bool = True
    num_layers: int = 1
    lstm_dropout: float = 0.1
    max_sequence_length: int = 32
    batch_size: int = 32
    learning_rate: float = 1e-3
    max_epochs: int = 10
    src_vocab_size: int | None = None
    tgt_vocab_size: int | None = None
    pad_id: int | None = None
    start_id: int | None = None
    end_id: int | None = None
