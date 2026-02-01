import os
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

CHANNELS = (1, 2, 3, 4, 5, 6, 8, 12)


class SyntheticDataset(IterableDataset):
    def __init__(
        self,
        B: int,
        root="/Data/yessin.moakher",
        channels=CHANNELS,
        fixed_c: int | None = None,
        allowed_channels: tuple[int, ...] | None = None,
    ):
        """
        Args:
            B: micro-batch size (number of samples per yielded batch)
            fixed_c: if set, always yield this many channels (e.g. 6)
            allowed_channels: if set (and fixed_c is None), randomly choose c from this set
        """
        super().__init__()
        self.B = int(B)
        self.root = root

        self.channels = tuple(channels)
        self.fixed_c = fixed_c
        self.allowed_channels = (
            tuple(allowed_channels) if allowed_channels is not None else None
        )

        self.files = {
            c: np.load(f"{self.root}/data_{c}.npy", mmap_mode="r")
            for c in self.channels
        }
        self.lens = {c: self.files[c].shape[0] for c in self.channels}

    def __iter__(self):
        wi = get_worker_info()
        rank = int(os.environ.get("RANK", "0"))
        worker_id = 0 if wi is None else wi.id
        base_seed = 199 + rank * 100_000 + worker_id * 1_000
        rng = np.random.default_rng(base_seed)

        while True:
            if self.fixed_c is not None:
                c = int(self.fixed_c)
            else:
                pool = (
                    self.allowed_channels
                    if self.allowed_channels is not None
                    else self.channels
                )
                c = int(rng.choice(pool))

            n = self.lens[c]
            start = int(rng.integers(0, n - self.B + 1))
            batch_np = self.files[c][start : start + self.B]

            x = torch.from_numpy(np.asarray(batch_np))
            yield x
