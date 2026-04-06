import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset_loader import build_class_index, collect_samples, stratified_split
from imaging_model import ImageClassificationDataset, build_backbone, build_transforms


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    if total == 0:
        return {"loss": 0.0, "acc": 0.0}

    return {"loss": total_loss / total, "acc": correct / total}


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    return {"loss": total_loss / max(1, total), "acc": correct / max(1, total)}


def parse_args():
    parser = argparse.ArgumentParser(description="Train medical imaging classifier")
    parser.add_argument("--data-dir", required=True, help="Dataset root directory")
    parser.add_argument("--output-dir", default="models/imaging", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = collect_samples(args.data_dir)
    class_to_idx = build_class_index(samples)
    train_samples, val_samples, test_samples = stratified_split(
        samples,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    train_tf, eval_tf = build_transforms(image_size=args.image_size)

    train_ds = ImageClassificationDataset(train_samples, class_to_idx, train_tf)
    val_ds = ImageClassificationDataset(val_samples, class_to_idx, eval_tf)
    test_ds = ImageClassificationDataset(test_samples, class_to_idx, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_backbone(
        backbone=args.backbone,
        num_classes=len(class_to_idx),
        pretrained=not args.no_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc": round(train_metrics["acc"], 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["acc"], 4),
        }
        history.append(row)
        print(row)

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            ckpt = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "num_classes": len(class_to_idx),
                "backbone": args.backbone,
                "image_size": args.image_size,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "best_val_acc": float(best_val_acc),
            }
            torch.save(ckpt, output_dir / "best_model.pt")

    test_metrics = evaluate(model, test_loader, criterion, device)
    summary = {
        "data_dir": args.data_dir,
        "samples_total": len(samples),
        "samples_train": len(train_samples),
        "samples_val": len(val_samples),
        "samples_test": len(test_samples),
        "num_classes": len(class_to_idx),
        "best_val_acc": round(float(best_val_acc), 4),
        "test_acc": round(float(test_metrics["acc"]), 4),
        "test_loss": round(float(test_metrics["loss"]), 4),
        "history": history,
        "class_to_idx": class_to_idx,
    }

    with (output_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Training completed.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()