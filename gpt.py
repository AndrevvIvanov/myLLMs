import torch
import torch.nn as nn
from embeddings import TokenEmbeddings, PositionalEmbeddings
from decoder import Decoder

class GPT(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int, num_heads: int, head_size: int, num_layers, dropout: float = 0.1, device: str = "cpu"):
        self.vocab_size
        