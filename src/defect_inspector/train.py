"""Train a defect classifier.

Example:
    python -m defect_inspector.train \
        --manifest data/manifest.csv --model compact_cnn \
        --epochs 20 --batch-size 32 --imbalance-strategy weighted_sampler \
        --out artifacts/models/compact_cnn.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from defect_inspector.data import build_dataloaders, CLASS_NAMES
from defect_inspector.models import build_model, count_parameters
from defect_inspector.utils import set_seed, ExperimentLogger


def evaluate_loader(model, loader, device, criterion=None):
    model.eval()
    total_loss, n = 0.0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if criterion is not None:
                total_loss += criterion(logits, y).item() * x.size(0)
            n += x.size(0)
            all_preds.append(logits.argmax(1).cpu())
            all_labels.append(y.cpu())
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    acc = (preds == labels).float().mean().item()
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    avg_loss = total_loss / n if criterion is not None else None
    return {"loss": avg_loss, "accuracy": acc, "macro_f1": macro_f1}


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, class_weights = build_dataloaders(
        manifest_path=Path(args.manifest),
        image_size=args.image_size,
        batch_size=args.batch_size,
        imbalance_strategy=args.imbalance_strategy,
        num_workers=args.num_workers,
    )

    model = build_model(args.model).to(device)
    print(f"Model: {args.model} ({count_parameters(model):,} trainable params) on {device}")

    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = -1.0
    best_state = None
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        scheduler.step()

        train_loss = running_loss / n_seen
        val_metrics = evaluate_loader(model, val_loader, device, criterion=nn.CrossEntropyLoss())
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(
            f"epoch {epoch:>3}/{args.epochs}  train_loss={train_loss:.4f}  "
            f"val_loss={val_metrics['loss']:.4f}  val_acc={val_metrics['accuracy']:.4f}  "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - start
    model.load_state_dict(best_state)
    test_metrics = evaluate_loader(model, test_loader, device)
    print(f"\nBest val macro-F1: {best_val_f1:.4f}")
    print(f"Test metrics (best-val checkpoint): {test_metrics}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": args.model,
            "state_dict": best_state,
            "class_names": CLASS_NAMES,
            "image_size": args.image_size,
            "args": vars(args),
            "test_metrics": test_metrics,
            "history": history,
        },
        out_path,
    )
    print(f"Saved checkpoint to {out_path}")

    ExperimentLogger().log_run(
        {
            "model": args.model,
            "params": count_parameters(model),
            "epochs": args.epochs,
            "imbalance_strategy": args.imbalance_strategy,
            "lr": args.lr,
            "seed": args.seed,
            "best_val_macro_f1": best_val_f1,
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "train_time_sec": round(elapsed, 1),
            "checkpoint": str(out_path),
        }
    )
    return test_metrics


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--model", default="compact_cnn", choices=["compact_cnn", "residual_cnn", "resnet18", "mobilenet_v2"])
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--imbalance-strategy", default="weighted_sampler_soft", choices=["weighted_sampler", "weighted_sampler_soft", "weighted_loss", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="artifacts/models/model.pt")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
