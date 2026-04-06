import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset_loader import collect_samples
from imaging_model import ImageClassificationDataset
from inference_model import load_trained_classifier


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained imaging model")
    parser.add_argument("--data-dir", required=True, help="Dataset root directory for evaluation")
    parser.add_argument("--checkpoint", default="models/imaging/best_model.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", default="models/imaging/eval_metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()

    loaded = load_trained_classifier(args.checkpoint)
    if loaded is None:
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model = loaded["model"]
    transform = loaded["transform"]
    idx_to_class = loaded["idx_to_class"]
    class_to_idx = {v: k for k, v in idx_to_class.items()}

    samples = collect_samples(args.data_dir)
    eval_ds = ImageClassificationDataset(samples, class_to_idx, transform)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    total = 0
    correct = 0

    with torch.no_grad():
        for x, y in eval_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    accuracy = correct / max(1, total)
    metrics = {
        "checkpoint": args.checkpoint,
        "data_dir": args.data_dir,
        "samples": total,
        "accuracy": round(float(accuracy), 4),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()