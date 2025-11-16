import argparse
import glob
import json
import os
from typing import Any, Dict, List

import matplotlib.pyplot as plt

try:
    import seaborn as sns  # type: ignore

    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False


def load_metrics(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def draw_confusion_matrix(cm: List[List[int]], labels: List[str], title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    if HAS_SEABORN:
        import numpy as np

        sns.heatmap(
            np.array(cm),
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
    else:
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        # annotate cells
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i][j], ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def model_name_from_metrics(path: str) -> str:
    base = os.path.basename(path)
    if base.startswith("metrics_") and base.endswith(".json"):
        return base[len("metrics_") : -len(".json")]
    return os.path.splitext(base)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render confusion matrices from metrics JSON files")
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=None,
        help="Paths to metrics JSON files (defaults to outputs/metrics_*.json)",
    )
    parser.add_argument(
        "--outputs", default="outputs", help="Directory to write images"
    )
    args = parser.parse_args()

    metrics_files = args.metrics
    if not metrics_files:
        metrics_files = sorted(glob.glob(os.path.join(args.outputs, "metrics_*.json")))

    if not metrics_files:
        print("No metrics JSON files found. Run training first.")
        return

    for mpath in metrics_files:
        data = load_metrics(mpath)
        cm = data.get("confusion_matrix")
        labels = data.get("labels", ["ham", "spam"])  # default order
        name = model_name_from_metrics(mpath)
        out_path = os.path.join(args.outputs, f"cm_{name}.png")
        title = f"Confusion Matrix - {name}"
        draw_confusion_matrix(cm, labels, title, out_path)
        print(f"Saved confusion matrix -> {out_path}")


if __name__ == "__main__":
    main()

