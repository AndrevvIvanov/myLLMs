import torch
import torch.nn as nn
from decoder import Decoder
from embeddings import PositionalEmbeddings, TokenEmbeddings


class GPT(nn.Module):

    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int, num_heads: int, head_size: int, num_layers, dropout: float = 0.1, device: str = "cpu") -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.device = device

        self.tokenEmbeddings_layer = TokenEmbeddings(vocab_size, emb_size)
        self.positionalEmbeddings_layer = PositionalEmbeddings(max_seq_len, emb_size)
        self.dropout_layer = nn.Dropout(dropout) 
        self.decoders = nn.Sequential(*[Decoder(num_heads, emb_size, head_size, max_seq_len, dropout) for _ in range(num_layers)])
        self.linear = nn.Linear(emb_size, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.tokenEmbeddings_layer(x)
        positional_embeddings = self.positionalEmbeddings_layer(x.shape[1])
        embeddings = token_embeddings + positional_embeddings
        embeddings_dropout = self.dropout_layer(embeddings)
        out = self.decoders(embeddings_dropout)
        out = self.linear(out)
        return out

    