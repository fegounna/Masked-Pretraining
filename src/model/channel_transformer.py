import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class MultiHeadAttention(nn.Module):
    """
    Thin wrapper around torch.nn.functional.scaled_dot_product_attention.
    Expects x: (B, L, D)
    Returns: (B, L, D)
    attn_mask: optional boolean mask broadcastable to (B, H, L, S), where True means "mask out"
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        qkv = self.qkv_proj(x)  # (B, L, 3D)
        q, k, v = rearrange(
            qkv, "b l (three h d) -> three b h l d", three=3, h=self.num_heads
        )

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=False,
        )
        out = rearrange(attn, "b h l d -> b l (h d)")
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(x)))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.feed_forward(self.norm2(x))
        return x


class ChannelEmbedding(nn.Module):
    """
    Adds:
    - CLS token at position 0
    - learned positional embeddings over channels (+1 for CLS)
    - learned mask token (used for pretraining masking)
    """

    def __init__(self, d_model: int, max_channels: int = 512):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_channels + 1

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Embedding(self.max_len, d_model)
        self.norm = nn.LayerNorm(d_model)

        self._init_parameters()

    def _init_parameters(self):
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, D)
        returns: (B, C+1, D) with CLS at index 0
        """
        b, c, d = x.shape
        assert d == self.d_model
        assert c + 1 <= self.max_len, f"C={c} exceeds max_channels={self.max_len - 1}"

        cls = self.cls_token.expand(b, 1, d)
        h = torch.cat([cls, x], dim=1)  # (B, C+1, D)

        pos_ids = torch.arange(c + 1, device=x.device).unsqueeze(0)  # (1, C+1)
        h = h + self.pos_embedding(pos_ids)

        return self.norm(h)
