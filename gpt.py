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

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        tok_emb = self.tokenEmbeddings_layer(token_ids)
        pos_emb = self.positionalEmbeddings_layer(token_ids.shape[1])
        
        x = self.dropout_layer(tok_emb + pos_emb)
        x = self.decoders(x)
        logits = self.linear(x)
        return logits

    def generate(self, x: torch.Tensor, max_new_tokens: int, do_sample: bool, temperature: float = 1.0, top_k = None, top_p = None) -> torch.Tensor:
        for _ in range(max_new_tokens):
            last_token_ids = x[:, -self.max_seq_len:]
            logits = self.forward(last_token_ids)
            if not do_sample or temperature == 0.0:
                probas_for_last_tok = torch.softmax(logits[:, -1,:], dim = -1)
                new_token = torch.unsqueeze(torch.argmax(probas_for_last_tok, dim = -1), dim = 1) 
            else:
                scaled_logits = logits[:, -1, :] / temperature
                if top_k is not None: 
                    top_values, _ = torch.topk(scaled_logits, k=top_k, dim=-1)
                    threshold = top_values[:, -1:]
                    mask = scaled_logits < threshold
                    scaled_logits = scaled_logits.masked_fill(mask, -float('Inf'))
                if top_p is not None: 
                    probas = torch.softmax(scaled_logits, dim = -1)
                    sorted_probs, sorted_indices = torch.sort(probas, dim=-1, descending=True)
                    cumulative_probas = torch.cumsum(sorted_probs, dim=-1)
                    sorted_mask = (cumulative_probas >= top_p)
                    sorted_mask[:, 0] = 0
                    original_mask = sorted_mask.scatter(-1, sorted_indices, sorted_mask)
                    scaled_logits = scaled_logits.masked_fill(original_mask, -float('Inf'))
                    
                probas_for_last_tok = torch.softmax(scaled_logits, dim = -1)
                new_token = torch.multinomial(probas_for_last_tok, num_samples=1)                 
            x = torch.cat((x, new_token), dim = 1)
        return x

    def save(self, path):
        torch.save({
            'model_state_dict': self.state_dict(),
            'vocab_size': self.vocab_size,
            'max_seq_len': self.max_seq_len,
            'emb_size': self.emb_size,
            'num_heads': self.num_heads,
            'head_size': self.head_size,
            'num_layers': self.num_layers
        }, path)
        
    @classmethod
    def load(cls, path, device):
        checkpoint = torch.load(path, map_location=device)
        model = cls(
            vocab_size=checkpoint['vocab_size'],
            max_seq_len=checkpoint['max_seq_len'],
            emb_size=checkpoint['emb_size'],
            num_heads=checkpoint['num_heads'],
            head_size=checkpoint['head_size'],
            num_layers=checkpoint['num_layers'],
            device=device
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        return model