from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.distributed as dist

from model.model import MultivariateEncoder, MaskedChannelPretrainer
from pretraining.dataloader import SyntheticDataset
from pretraining.utils import warmup_cosine_lr, ddp_setup, is_main, ddp_cleanup


@dataclass
class PretrainConfig:
    # data
    root: str = "/Data/yessin.moakher"
    micro_batch_size: int = 512
    num_workers: int = 2
    pin_memory: bool = True

    # model
    d_model: int = 256
    num_heads: int = 8
    d_ff: int = 1024
    num_layers: int = 8
    max_channels: int = 64

    mantis_model_name: str = "paris-noah/Mantis-8M"
    mantis_device: str = "cuda"
    mantis_cache_dir: str | None = "/Data/yessin.moakher/mantis"

    # masking pretrain
    mask_ratio: float = 0.25

    # optimization
    lr: float = 2e-3
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8

    # schedule
    total_steps: int = 2000
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1

    # Curriculum Learning
    phase1_fixed_channel: int = 6
    phase1_mask_ratio: float = 0.15  # DO LATER
    phase1_end: int = 200
    phase2_allowed_channels: tuple = (4, 6, 8)
    phase2_end = 800

    # training
    amp: bool = True
    grad_clip_norm: float = 1.0
    log_every: int = 50
    save_every: int = 500
    out_dir: str = "/Data/yessin.moakher/runs_pretrain"


def make_loader(ds, cfg):
    return DataLoader(
        ds,
        batch_size=None,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )


# Do some Debugging print what each GPU is having as channels etc, indices etc.


def main():
    cfg = PretrainConfig()

    ddp, rank, world_size, local_rank = ddp_setup()
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    out_dir = Path(cfg.out_dir)
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)

    ds_phase1 = SyntheticDataset(
        B=cfg.micro_batch_size, root=cfg.root, fixed_c=cfg.phase1_fixed_channel
    )
    dl_phase1 = make_loader(ds_phase1, cfg)

    ds_phase2 = SyntheticDataset(
        B=cfg.micro_batch_size,
        root=cfg.root,
        allowed_channels=cfg.phase2_allowed_channels,
    )
    dl_phase2 = make_loader(ds_phase2, cfg)

    ds_phase3 = SyntheticDataset(B=cfg.micro_batch_size, root=cfg.root)  # full CHANNELS
    dl_phase3 = make_loader(ds_phase3, cfg)

    encoder = MultivariateEncoder(cfg).to(device)
    model = MaskedChannelPretrainer(encoder).to(device)
    if ddp:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: warmup_cosine_lr(
            s,
            warmup_steps=cfg.warmup_steps,
            total_steps=cfg.total_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        ),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    model.train()

    it = iter(dl_phase1)

    pbar = tqdm(
        range(cfg.total_steps),
        disable=not is_main(),
        dynamic_ncols=True,
        smoothing=0.05,
        desc="pretrain",
    )

    for step in pbar:
        if step == cfg.phase1_end:
            it = iter(dl_phase2)
            if is_main():
                tqdm.write("Switched to Phase 2")

        if step == cfg.phase2_end:
            it = iter(dl_phase3)
            if is_main():
                tqdm.write("Switched to Phase 3: full channel mix")

        x = next(it)

        x = x.to(device, non_blocking=True)
        if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            x = x.float()

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=cfg.amp):
            loss, stats = model(x, mask_ratio=cfg.mask_ratio)

        with torch.no_grad():
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(stats["masked_sum"], op=dist.ReduceOp.SUM)
                dist.all_reduce(stats["total_sum"], op=dist.ReduceOp.SUM)

            masked_frac = (stats["masked_sum"] / stats["total_sum"]).item()

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if is_main() and ((step + 1) % cfg.log_every == 0):
            lr = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                loss=f"{loss.item():.5f}", lr=f"{lr:.3e}", masked=f"{masked_frac:.3f}"
            )

            tqdm.write(
                f"step {step + 1:>7}/{cfg.total_steps} | loss {loss.item():.5f} | lr {lr:.3e} | masked {masked_frac:.3f}"
            )

        if is_main() and ((step + 1) % cfg.save_every == 0):
            ckpt = {
                "step": step + 1,
                "cfg": cfg.__dict__,
                "model": model.module.state_dict() if ddp else model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            }
            path = out_dir / f"ckpt_step_{step + 1}.pt"
            torch.save(ckpt, path)
            tqdm.write(f"saved: {path}")

    ddp_cleanup()


if __name__ == "__main__":
    main()
