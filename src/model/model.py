import os
import torch
import torch.nn as nn

from mantis.architecture import Mantis8M
from model.channel_transformer import ChannelEmbedding, TransformerEncoderLayer


class MultivariateEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.freeze_mantis = getattr(cfg, "freeze_mantis", True)

        if cfg.mantis_cache_dir is not None:
            os.environ["HF_HOME"] = cfg.mantis_cache_dir
            os.environ["HUGGINGFACE_HUB_CACHE"] = cfg.mantis_cache_dir

        self.mantis = Mantis8M(device=cfg.mantis_device).from_pretrained(
            cfg.mantis_model_name, cache_dir=cfg.mantis_cache_dir
        )

        self._set_mantis_trainable(not self.freeze_mantis)

        self.channel_emb = ChannelEmbedding(
            d_model=cfg.d_model, max_channels=cfg.max_channels
        )

        self.channel_tr = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=cfg.d_model, num_heads=cfg.num_heads, d_ff=cfg.d_ff
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def _set_mantis_trainable(self, trainable: bool):
        """Enable/disable gradients for Mantis and set initial mode."""
        for p in self.mantis.parameters():
            p.requires_grad = trainable
        if not trainable:
            self.mantis.eval()

    def encode_channels(self, x: torch.Tensor) -> torch.Tensor:
        """Encode each channel independently through Mantis.
        Args:
            x: (B, C, T) time series
        Returns:
            h: (B, C, D) Mantis embeddings
        """
        B, C, T = x.shape

        if self.freeze_mantis:
            with torch.no_grad():
                h = self.mantis(x.view(B * C, 1, T)).view(B, C, -1)
        else:
            h = self.mantis(x.view(B * C, 1, T)).view(B, C, -1)

        return h

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_mantis:
            self.mantis.eval()
        else:
            self.mantis.train(mode)
        return self

    def forward_from_embeddings(
        self, time_embeddings: torch.Tensor, attention_mask=None
    ) -> torch.Tensor:
        # time_embeddings: (B,C,D)
        h = self.channel_emb(time_embeddings)  # (B,C+1,D)
        for layer in self.channel_tr:
            h = layer(h, attn_mask=attention_mask)
        return self.final_norm(h)

    def forward(self, x: torch.Tensor, attention_mask=None) -> torch.Tensor:
        time_embeddings = self.encode_channels(x)  # (B,C,D)
        return self.forward_from_embeddings(time_embeddings, attention_mask)


class Classifier(nn.Module):
    def __init__(
        self,
        encoder: MultivariateEncoder,
        num_classes: int,
        hidden_dim: int | None = None,
    ):
        super().__init__()
        self.encoder = encoder
        in_dim = encoder.d_model

        if hidden_dim is None:
            self.head = nn.Linear(in_dim, num_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, T) Time Series
        Returns:
            logits: (B, num_classes)
        """
        h = self.encoder(x)
        cls_embedding = h[:, 0, :]
        return self.head(cls_embedding)


class MaskedChannelPretrainer(nn.Module):
    def __init__(self, encoder: MultivariateEncoder):
        super().__init__()
        self.encoder = encoder
        d = encoder.d_model
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.mask_token, std=0.02)

        self.pred = nn.Linear(d, d)

    def sample_mask(self, B, C, ratio, device):
        m = torch.rand(B, C, device=device) < ratio
        if C > 1:
            all_masked = m.all(dim=1)
            if all_masked.any():
                idx = torch.randint(0, C, (all_masked.sum().item(),), device=device)
                m[all_masked, idx] = False
        return m

    def forward(self, x: torch.Tensor, mask_ratio):
        z_tgt = self.encoder.encode_channels(x)  # (B,C,D)

        B, C, D = z_tgt.shape
        m = self.sample_mask(B, C, mask_ratio, z_tgt.device)  # (B,C) bool

        z_in = torch.where(m.unsqueeze(-1), self.mask_token.expand(B, C, D), z_tgt)

        h = self.encoder.forward_from_embeddings(z_in)  # (B,C+1,D)
        z_pred = self.pred(h[:, 1:, :])  # (B,C,D)

        # cosine masked loss
        zp = torch.nn.functional.normalize(z_pred, dim=-1)
        zt = torch.nn.functional.normalize(z_tgt, dim=-1)
        loss_per = 1.0 - (zp * zt).sum(dim=-1)  # (B,C)

        m_f = m.float()
        den = m_f.sum().clamp_min(1.0)
        loss = (loss_per * m_f).sum() / den

        stats = {
            "masked_sum": m_f.sum(),
            "total_sum": torch.tensor(float(B * C), device=x.device),
        }
        return loss, stats
