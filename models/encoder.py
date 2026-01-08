import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# -- sinusoidal position embeddings so the model knows frame order --
class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=500):
        super().__init__()
        pe = torch.zeros(max_seq_len, dim)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        # standard log-space division trick
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x shape: (batch, seq_len, dim)
        return x + self.pe[:x.size(1)]


# -- main encoder: takes landmark sequences and compresses them --
class TemporalCompressor(nn.Module):
    """
    Transformer-based encoder that compresses variable-length
    pose sequences into a fixed set of latent vectors using
    learned queries + cross-attention.
    """
    def __init__(
        self,
        input_dim=225,
        hidden_dim=192,
        n_layers=3,
        n_heads=6,
        num_queries=24,
        drop_rate=0.15,
    ):
        super().__init__()

        # project raw landmarks to hidden dim
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embed = SinusoidalPositionEmbedding(hidden_dim)

        # transformer encoder stack
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dropout=drop_rate,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers)

        # learned compression queries (like perceiver / bottleneck tokens)
        self.compress_queries = nn.Parameter(
            torch.randn(num_queries, hidden_dim)
        )

        # cross attention to compress encoder output
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, batch_first=True
        )

        # temporal smoothing after compression
        self.temporal_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, landmarks, padding_mask=None, mask_ratio=0.0):
        """
        landmarks:    (B, T, 225) raw pose features
        padding_mask: (B, T) with 1=valid, 0=pad
        mask_ratio:   fraction of latent tokens to zero out during training
        """
        B, T, _ = landmarks.shape

        x = self.proj(landmarks)
        x = self.pos_embed(x)

        # transformer wants True for positions to IGNORE
        if padding_mask is not None:
            key_mask = (padding_mask == 0)
        else:
            key_mask = None

        encoded = self.transformer(x, src_key_padding_mask=key_mask)

        # expand queries for whole batch
        queries = self.compress_queries.unsqueeze(0).expand(B, -1, -1)

        # cross-attend: queries attend to full encoder output
        compressed, _ = self.cross_attn(
            queries, encoded, encoded, key_padding_mask=key_mask
        )

        # randomly mask some latent tokens during training for robustness
        if self.training and mask_ratio > 0:
            drop_mask = (
                torch.rand(B, compressed.size(1), device=compressed.device)
                < mask_ratio
            )
            compressed = compressed.masked_fill(drop_mask.unsqueeze(-1), 0.0)

        # smooth with 1d conv
        h = compressed.transpose(1, 2)  # (B, D, K)
        h = self.temporal_conv(h)
        h = h.transpose(1, 2)           # (B, K, D)

        return self.layer_norm(h)


# -- full model: encoder + projection to T5's expected dim --
class SignLangEncoder(nn.Module):
    """
    Wraps the temporal compressor and projects output
    to match T5-small's hidden size (512).
    """
    def __init__(self):
        super().__init__()
        self.encoder = TemporalCompressor()
        # 192 -> 512 to match t5-small
        self.bridge = nn.Linear(192, 512)

    def forward(self, landmarks, padding_mask=None, mask_ratio=0.12):
        compressed = self.encoder(landmarks, padding_mask, mask_ratio)
        return self.bridge(compressed)  # (B, K, 512)
