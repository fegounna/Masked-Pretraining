from dataclasses import dataclass


@dataclass
class MaskedTransformerConfig:
    mantis_model_name: str = "paris-noah/Mantis-8M"
    mantis_device: str = "cuda"
    mantis_cache_dir: str | None = "/Data/yessin.moakher/mantis"

    d_model: int = 256
    max_channels: int = 64
    num_heads: int = 8
    d_ff: int = 256 * 4
    num_layers: int = 8
