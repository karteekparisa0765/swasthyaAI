import argparse
import json

from symptom_disease_model import train_symptom_classifier


def parse_args():
    p = argparse.ArgumentParser(description="Train symptom-to-disease text model")
    p.add_argument("--csv", default="Symptom2Disease.csv", help="Path to symptom disease CSV")
    p.add_argument("--model-path", default="models/symptom_disease/model.joblib")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--max-features", type=int, default=50000)
    return p.parse_args()


def main():
    args = parse_args()
    metrics = train_symptom_classifier(
        csv_path=args.csv,
        model_path=args.model_path,
        test_size=args.test_size,
        random_state=args.seed,
        min_df=args.min_df,
        max_features=args.max_features,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()