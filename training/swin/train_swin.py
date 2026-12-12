"""
Entraînement Swin Transformer Small — classification IRM (3 classes).
Données : data_splits/train, val, test (créés par swin_mri_pipeline.ipynb).
Multi-GPU : DataParallel automatique si plusieurs CUDA devices (ex. 2× T4).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import timm
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data_splits"
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
BEST_WEIGHTS_NAME = "swin_small_best_weights.pth"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SWIN_MODEL_NAME = "swin_small_patch4_window7_224"


class SwinClassificationHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.projection = nn.Linear(in_features, in_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.act(self.projection(x))
        x = self.dropout(x)
        return self.classifier(x)


def build_swin_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    backbone = timm.create_model(SWIN_MODEL_NAME, pretrained=pretrained, num_classes=0)

    class SwinClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.head = SwinClassificationHead(backbone.num_features, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.backbone(x))

    return SwinClassifier()


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def wrap_model(model: nn.Module, device: torch.device) -> nn.Module:
    model = model.to(device)
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpus > 1:
        model = nn.DataParallel(model)
        print(f"DataParallel actif sur {n_gpus} GPUs")
    return model


def freeze_backbone(model: nn.Module) -> None:
    raw = unwrap_model(model)
    for param in raw.backbone.parameters():
        param.requires_grad = False


def unfreeze_last_stages(model: nn.Module, num_stages: int = 2) -> None:
    raw = unwrap_model(model)
    for param in raw.backbone.parameters():
        param.requires_grad = False
    total_stages = len(raw.backbone.layers)
    start_stage = max(0, total_stages - num_stages)
    for i in range(start_stage, total_stages):
        for param in raw.backbone.layers[i].parameters():
            param.requires_grad = True
    if hasattr(raw.backbone, "norm"):
        for param in raw.backbone.norm.parameters():
            param.requires_grad = True
    for param in raw.head.parameters():
        param.requires_grad = True


def get_dataloaders(data_dir: Path, batch_size: int, num_workers: int):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )
    for split in ("train", "val", "test"):
        if not (data_dir / split).is_dir():
            raise FileNotFoundError(f"Missing {data_dir / split}")
    train_ds = datasets.ImageFolder(str(data_dir / "train"), transform=transform)
    val_ds = datasets.ImageFolder(str(data_dir / "val"), transform=transform)
    test_ds = datasets.ImageFolder(str(data_dir / "test"), transform=transform)
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **kwargs)
    return train_loader, val_loader, test_loader, train_ds.classes


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, use_amp):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--phase1-epochs", type=int, default=5)
    parser.add_argument("--phase2-epochs", type=int, default=15)
    parser.add_argument("--phase1-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    n_gpus = torch.cuda.device_count() if use_amp else 0
    if use_amp:
        torch.backends.cudnn.benchmark = True
        for i in range(n_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    # Sur multi-GPU, augmenter le batch total pour alimenter chaque carte
    if n_gpus > 1:
        args.batch_size = args.batch_size * n_gpus
        print(f"Batch size total ajusté à {args.batch_size} ({n_gpus} GPUs)")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.checkpoint_dir / BEST_WEIGHTS_NAME

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        args.data_dir, args.batch_size, args.num_workers
    )
    model = wrap_model(build_swin_model(len(class_names), pretrained=True), device)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler(device=device.type, enabled=use_amp)
    best_acc, best_state = 0.0, None

    def run_phase(epochs, lr, freeze):
        nonlocal best_acc, best_state
        if freeze:
            freeze_backbone(model)
            for p in unwrap_model(model).head.parameters():
                p.requires_grad = True
        else:
            unfreeze_last_stages(model, 2)
        opt = AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=lr,
            weight_decay=args.weight_decay,
        )
        sched = (
            ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2) if not freeze else None
        )
        for _ in range(epochs):
            train_one_epoch(model, train_loader, criterion, opt, device, scaler, use_amp)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp)
            if sched:
                sched.step(val_loss)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {
                    k: v.cpu().clone() for k, v in unwrap_model(model).state_dict().items()
                }

    run_phase(args.phase1_epochs, args.phase1_lr, freeze=True)
    if best_state:
        unwrap_model(model).load_state_dict(best_state)
    run_phase(args.phase2_epochs, args.phase2_lr, freeze=False)
    if best_state:
        torch.save(best_state, weights_path)
    print(f"Best val_accuracy={best_acc:.4f} | saved {weights_path}")


if __name__ == "__main__":
    main()
