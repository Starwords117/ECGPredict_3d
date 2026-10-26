# -*- coding: utf-8 -*-
"""1D U-Net + 瓶颈 Transformer(导联槽位 → 12 导联)。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout, k=5):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2),
                         nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv1d(cout, cout, k, padding=k // 2),
                         nn.GroupNorm(8, cout), nn.SiLU())


class TransformerBlock(nn.Module):
    def __init__(self, d, heads=4, ff=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * ff), nn.GELU(), nn.Linear(d * ff, d))

    def forward(self, x):
        b, c, t = x.shape
        h = self.n1(x.reshape(b, c, t).transpose(1, 2))
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h.transpose(1, 2).reshape(b, c, t)
        h = self.n2(x.transpose(1, 2))
        x = x + self.ff(h).transpose(1, 2)
        return x


class UNet1D(nn.Module):
    """in_ch → 12 导联;3 级下采样(×8),瓶颈 2×Transformer + 可选元数据 FiLM;槽位全局跳连。"""

    def __init__(self, in_ch=26, width=(32, 64, 128, 256), n_leads=12, meta_dim=0):
        super().__init__()
        w1, w2, w3, w4 = width
        self.meta_dim = meta_dim
        self.stem = nn.Conv1d(in_ch, w1, 7, padding=3)
        self.d1 = block(w1, w2)
        self.d2 = block(w2, w3)
        self.d3 = block(w3, w4)
        if meta_dim > 0:
            self.meta_mlp = nn.Sequential(nn.Linear(meta_dim, 128), nn.SiLU(),
                                          nn.Linear(128, 2 * w4))
        self.tr = nn.Sequential(TransformerBlock(w4), TransformerBlock(w4))
        self.u3 = block(w4 + w3, w3)
        self.u2 = block(w3 + w2, w2)
        self.u1 = block(w2 + w1, w1)
        self.head = nn.Sequential(nn.Conv1d(w1 + 12, w1, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(w1, n_leads, 3, padding=1))
        self.pool = nn.AvgPool1d(2, 2)

    def forward(self, x, slots, meta=None):
        s1 = self.stem(x)
        s2 = self.d1(self.pool(s1))
        s3 = self.d2(self.pool(s2))
        h = self.d3(self.pool(s3))
        if self.meta_dim > 0:
            m = meta if meta is not None else torch.zeros(x.shape[0], self.meta_dim,
                                                          device=x.device, dtype=x.dtype)
            gb = self.meta_mlp(m)
            gamma, beta = gb[:, :h.shape[1]], gb[:, h.shape[1]:]
            h = h * (1 + gamma[:, :, None]) + beta[:, :, None]
        h = self.tr(h)
        h = F.interpolate(h, scale_factor=2, mode='linear', align_corners=False)
        h = self.u3(torch.cat([h, s3], 1))
        h = F.interpolate(h, scale_factor=2, mode='linear', align_corners=False)
        h = self.u2(torch.cat([h, s2], 1))
        h = F.interpolate(h, scale_factor=2, mode='linear', align_corners=False)
        h = self.u1(torch.cat([h, s1], 1))
        return self.head(torch.cat([h, slots], 1))
