import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class CausualAttention(nn.Module):
    def __init__(self, n_embb, n_head, trans_dropout):
        super().__init__()
        self.n_embb, self.n_head, self.trans_dropout = n_embb, n_head, trans_dropout
        self.c_att = nn.Linear(n_embb, n_embb * 3)
        self.c_proj = nn.Linear(n_embb, n_embb)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.resid_dropout = nn.Dropout(trans_dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_att(x).split(self.n_embb, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False,
                                           dropout_p=self.trans_dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, n_embb, trans_dropout):
        super().__init__()
        self.c_fc = nn.Linear(n_embb, n_embb * 4)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(n_embb * 4, n_embb)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.dropout = nn.Dropout(trans_dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, n_embb, n_head, trans_dropout):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(n_embb)
        self.layernorm2 = nn.LayerNorm(n_embb)
        self.att = CausualAttention(n_embb, n_head, trans_dropout)
        self.mlp = MLP(n_embb, trans_dropout)

    def forward(self, x):
        x = x + self.att(self.layernorm1(x))
        x = x + self.mlp(self.layernorm2(x))
        return x


class GPT(nn.Module):
    """Transformer encoder kiểu GPT (attention 2 chiều) + mean pooling + head phân loại.
    Tên các lớp giữ nguyên như notebook để load được checkpoint cũ từ Colab."""

    def __init__(self, vocab_size, n_head=config.n_head, n_embb=config.n_embb, n_layer=config.n_layer,
                 block_size=config.block_size, dropout=config.dropout,
                 trans_dropout=config.trans_dropout, num_class=config.num_class):
        super().__init__()
        self.n_layer = n_layer
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(vocab_size, n_embb),
            wpe=nn.Embedding(block_size, n_embb),
            drop=nn.Dropout(trans_dropout),
            h=nn.ModuleList([Block(n_embb, n_head, trans_dropout) for _ in range(n_layer)]),
            ln_f=nn.LayerNorm(n_embb),
        ))
        self.fc1 = nn.Sequential(nn.Linear(n_embb, n_embb), nn.BatchNorm1d(n_embb), nn.ReLU(), nn.Dropout(dropout))
        self.fc2 = nn.Linear(n_embb, num_class)
        self.apply(self._init_weight)

    def _init_weight(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def config_optimizer(self, weight_decay, lr):
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        optim_groups = [
            {'params': [p for p in params.values() if p.dim() >= 2], 'weight_decay': weight_decay},
            {'params': [p for p in params.values() if p.dim() < 2], 'weight_decay': 0},
        ]
        return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    def forward(self, x):
        B, T = x.shape
        x_emb = self.transformer.wte(x)
        p_emb = self.transformer.wpe(torch.arange(T, device=x.device))
        x = self.transformer.drop(x_emb + p_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        x = x.mean(dim=1)
        return self.fc2(self.fc1(x))
