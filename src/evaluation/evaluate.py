import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from sklearn.preprocessing import LabelEncoder

from aeon.datasets import load_classification

from model.model import Classifier, MultivariateEncoder
from model.model_config import MaskedTransformerConfig
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR


@dataclass
class FineTuningConfig:
    dataset_name: str = "LSST"
    data_dir: str = "/Data/yessin.moakher/UEA"

    batch_size: int = 256
    num_epochs: int = 100
    lr: float = 2e-3
    warmup_epochs: int = 10
    min_lr: float = 1e-6
    weight_decay: float = 1e-2
    resize_to: int = 512
    num_workers: int = 4

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    linear_probe: bool = False  # True = train head only


class AeonTSClassificationDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def accuracy_from_logits(logits, y):
    return (logits.argmax(dim=-1) == y).float().mean().item()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, acc_sum, n = 0.0, 0.0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        loss_sum += loss.item()
        acc_sum += accuracy_from_logits(logits, y)
        n += 1

    return loss_sum / n, acc_sum / n


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, acc_sum, n = 0.0, 0.0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        acc_sum += accuracy_from_logits(logits, y)
        n += 1

    return loss_sum / n, acc_sum / n


def load_pretrained_after_mantis(
    encoder,
    ckpt_path: str,
    device: str,
    verbose: bool = True,
):
    ckpt = torch.load(ckpt_path, map_location=device)

    sd = ckpt["model"]
    enc_sd = {
        k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")
    }

    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)

    if verbose:
        print(f"[load_pretrained_after_mantis] loaded from: {ckpt_path}")
        if missing:
            print(f"  missing keys ({len(missing)}):")
            for k in missing[:30]:
                print("   -", k)
            if len(missing) > 30:
                print("   ...")
        if unexpected:
            print(f"  unexpected keys ({len(unexpected)}):")
            for k in unexpected[:30]:
                print("   -", k)
            if len(unexpected) > 30:
                print("   ...")
    return ckpt


def main():
    ft = FineTuningConfig()

    torch.manual_seed(0)
    np.random.seed(0)

    X_train, y_train = load_classification(
        ft.dataset_name, split="train", extract_path=ft.data_dir
    )
    X_test, y_test = load_classification(
        ft.dataset_name, split="test", extract_path=ft.data_dir
    )

    # Encode string labels to int
    le = LabelEncoder()
    le.fit(np.concatenate([y_train, y_test]))

    y_train_i = le.transform(y_train)
    y_test_i = le.transform(y_test)
    num_classes = len(le.classes_)

    print("Classes:", le.classes_)
    print("Num classes:", num_classes)

    X_train_t = torch.from_numpy(X_train).float()
    X_train_t = F.interpolate(
        X_train_t, size=ft.resize_to, mode="linear", align_corners=False
    )

    X_test_t = torch.from_numpy(X_test).float()
    X_test_t = F.interpolate(
        X_test_t, size=ft.resize_to, mode="linear", align_corners=False
    )

    train_ds = AeonTSClassificationDataset(X_train_t, y_train_i)
    test_ds = AeonTSClassificationDataset(X_test_t, y_test_i)

    train_loader = DataLoader(
        train_ds,
        batch_size=ft.batch_size,
        shuffle=True,
        num_workers=ft.num_workers,
        pin_memory=ft.device.startswith("cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=ft.batch_size,
        shuffle=False,
        num_workers=ft.num_workers,
        pin_memory=ft.device.startswith("cuda"),
    )

    # Model
    cfg = MaskedTransformerConfig()
    cfg.freeze_mantis = False
    print(cfg)
    encoder = MultivariateEncoder(cfg)

    ckpt_path = "/Data/yessin.moakher/runs_pretrain/ckpt_step_2000.pt"
    load_pretrained_after_mantis(
        encoder,
        ckpt_path=ckpt_path,
        device="cpu",
        verbose=True,
    )

    model = Classifier(encoder, num_classes=num_classes).to(ft.device)

    # Linear probe or finetune
    if ft.linear_probe:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print("Mode: LINEAR PROBE")
    else:
        print("Mode: FINETUNE (Mantis remains frozen)")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")

    print("freeze_mantis:", model.encoder.freeze_mantis)
    print("mantis train mode:", model.encoder.mantis.training)
    print(
        "any mantis grads enabled:",
        any(p.requires_grad for p in model.encoder.mantis.parameters()),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        trainable_params, lr=ft.lr, weight_decay=ft.weight_decay
    )

    warmup_epochs = min(ft.warmup_epochs, ft.num_epochs - 1)  # keep sane
    cosine_epochs = ft.num_epochs - warmup_epochs

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1e-3,  # start at lr*1e-3 (adjust if you want)
        end_factor=1.0,
        total_iters=warmup_epochs,
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=ft.min_lr,
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    for epoch in range(1, ft.num_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, ft.device
        )
        te_loss, te_acc = evaluate(model, test_loader, criterion, ft.device)

        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d} | lr {lr_now:.6e} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"test loss {te_loss:.4f} acc {te_acc:.4f}"
        )


if __name__ == "__main__":
    main()
