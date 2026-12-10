import math
import torch
import torch.nn as nn

class HeadAttention(nn.Module):

    def __init__(self, emb_size: int, head_size: int, max_seq_len: int) -> None :
        super().__init__()
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len
        self.w_k = nn.Linear(emb_size, head_size)
        self.w_q = nn.Linear(emb_size, head_size)
        self.w_v = nn.Linear(emb_size, head_size)
        self.mask = torch.tril(torch.ones(max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.w_k(x)
        q = self.w_q(x)
        v = self.w_v(x)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        seq_len = x.shape[1]
        scores = scores.masked_fill(self.mask[:seq_len, :seq_len] == 0, float('-inf'))
        weights = scores.softmax(dim=-1)
        out = weights @ v
        return out


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        self.heads = nn.ModuleList([HeadAttention(emb_size, head_size, max_seq_len) for _ in range(num_heads)])
        self.w_o = nn.Linear(head_size*num_heads, emb_size)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [head(x) for head in self.heads]
        outs_concatenated = torch.cat(outs, dim = -1)
        out = self.dropout_layer(self.w_o(outs_concatenated))
        return out


class FeedForward(nn.Module):
    def __init__(self, emb_size: int, dropout: float = 0.1) -> None: 
        super().__init__()
        self.emb_size = emb_size
        self.dropout = dropout

        self.w_1 = nn.Linear(emb_size, 4 * emb_size)
        self.relu = nn.ReLU()
        self.w_2 = nn.Linear(4 * emb_size, emb_size)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_1o = self.w_1(x)
        w_1or = self.relu(w_1o)
        out = self.w_2(w_1or)
        out = self.dropout_layer(out)
        return out
    
class Decoder(nn.Module):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        self.multi_head_attention = MultiHeadAttention(num_heads, emb_size, head_size, max_seq_len, dropout)
        self.feed_forward = FeedForward(emb_size, dropout)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.multi_head_attention(x) + x
        out1_normed = self.norm1(out1) 
        out2 = self.feed_forward(out1_normed) + out1_normed
        out2_normed = self.norm2(out2)
        return out2_normed