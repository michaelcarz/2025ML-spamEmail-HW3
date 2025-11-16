import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import joblib


LABELS = ["ham", "spam"]


@dataclass
class Metrics:
    model: str
    labels: List[str]
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    support_per_class: Dict[str, int]
    confusion_matrix: List[List[int]]


def load_data(path: str) -> Tuple[List[str], List[str]]:
    if not os.path.exists(path):
        print(
            f"Dataset not found: {path}. Expected CSV with no header, col0=label, col1=text.",
            file=sys.stderr,
        )
        sys.exit(1)
    texts: List[str] = []
    labels: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                # Skip malformed rows
                continue
            label = row[0].strip()
            text = row[1].strip()
            if not text:
                continue
            labels.append(label)
            texts.append(text)
    if not texts:
        print("No valid rows found in dataset.", file=sys.stderr)
        sys.exit(1)
    return texts, labels


def ensure_dirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_pipelines() -> Dict[str, Pipeline]:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        strip_accents="unicode",
        stop_words=None,
    )
    return {
        "logreg": Pipeline(
            [
                ("tfidf", vectorizer),
                (
                    "clf",
                    LogisticRegression(
                        solver="liblinear", max_iter=1000, random_state=42
                    ),
                ),
            ]
        ),
        "mnb": Pipeline(
            [("tfidf", vectorizer), ("clf", MultinomialNB())]
        ),
        "linsvm": Pipeline(
            [("tfidf", vectorizer), ("clf", LinearSVC(random_state=42))]
        ),
    }


def evaluate(y_true: List[str], y_pred: List[str], model_name: str) -> Metrics:
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    support_per_class = {label: int(report.get(label, {}).get("support", 0)) for label in LABELS}
    return Metrics(
        model=model_name,
        labels=LABELS,
        accuracy=acc,
        precision_macro=float(report.get("macro avg", {}).get("precision", 0.0)),
        recall_macro=float(report.get("macro avg", {}).get("recall", 0.0)),
        f1_macro=float(report.get("macro avg", {}).get("f1-score", 0.0)),
        f1_weighted=float(report.get("weighted avg", {}).get("f1-score", 0.0)),
        support_per_class=support_per_class,
        confusion_matrix=cm.astype(int).tolist(),
    )


def save_metrics(metrics: Metrics, out_dir: str) -> str:
    ensure_dirs(out_dir)
    path = os.path.join(out_dir, f"metrics_{metrics.model}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(metrics), f, ensure_ascii=False, indent=2)
    return path


def save_model(pipeline: Pipeline, name: str, out_dir: str) -> str:
    ensure_dirs(out_dir)
    path = os.path.join(out_dir, f"model_{name}.joblib")
    joblib.dump(pipeline, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SMS spam classifiers")
    parser.add_argument(
        "--data",
        default=os.path.join("data", "sms_spam_no_header.csv"),
        help="Path to CSV (no header; col0=label, col1=text)",
    )
    parser.add_argument(
        "--outputs",
        default="outputs",
        help="Directory to write models and metrics",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Test size fraction"
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["logreg"],
        choices=["logreg", "mnb", "linsvm"],
        help="Subset of models to train",
    )
    args = parser.parse_args()

    texts, labels = load_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=args.test_size, random_state=42, stratify=labels
    )

    pipelines = build_pipelines()
    ensure_dirs(args.outputs)

    for name in args.models:
        pipe = pipelines[name]
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = evaluate(y_test, y_pred, model_name=name)
        mpath = save_metrics(metrics, args.outputs)
        modpath = save_model(pipe, name, args.outputs)
        print(f"Saved metrics -> {mpath}")
        print(f"Saved model   -> {modpath}")


if __name__ == "__main__":
    main()

