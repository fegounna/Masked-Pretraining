import os
import torch
import math
import torch.distributed as dist


def warmup_cosine_lr(
    step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float
) -> float:
    """
    returns multiplicative factor for base lr
    """
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)

    # cosine from 1 -> min_lr_ratio over remaining steps
    t = (step - warmup_steps) / max(1, (total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def ddp_setup():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 1, 0  # ddp, rank, world_size, local_rank

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return True, rank, world_size, local_rank


def is_main():
    return (
        (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
    )


def ddp_cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
