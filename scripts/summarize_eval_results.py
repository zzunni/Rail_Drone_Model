"""Combine Step 4 evaluation summaries and optionally plot key metrics."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
PLOT_DIR = PROJECT_ROOT / "outputs" / "images" / "eval_plots"
OUT_PATH = LOG_DIR / "eval_summary_all.csv"


def main() -> None:
    summary_paths = sorted(
        path
        for path in LOG_DIR.glob("eval_*_summary.csv")
        if path.name != "eval_summary_all.csv"
    )
    if not summary_paths:
        print("No evaluation summary CSVs found under outputs/logs/.")
        return

    rows = []
    fieldnames: list[str] = []
    for path in summary_paths:
        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not fieldnames:
                fieldnames = list(reader.fieldnames or [])
            for row in reader:
                row["summary_file"] = path.name
                rows.append(row)

    if "summary_file" not in fieldnames:
        fieldnames.append("summary_file")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Combined summary: {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print_table(rows)
    make_plots(rows)


def print_table(rows: list[dict[str, str]]) -> None:
    columns = [
        "dataset",
        "split",
        "method",
        "selected_rate",
        "missing_rate",
        "mean_jitter",
        "switch_proxy_rate",
        "mean_bottom_center_error",
        "fps",
    ]
    widths = {column: max(len(column), 10) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(widths[column], len(str(row.get(column, ""))))

    header = "  ".join(column.ljust(widths[column]) for column in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns))


def make_plots(rows: list[dict[str, str]]) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / ".matplotlib"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; skipping plots.")
        return

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for metric in ("mean_jitter", "switch_proxy_rate", "selected_rate"):
        plot_metric(rows, metric, plt)


def plot_metric(rows: list[dict[str, str]], metric: str, plt) -> None:
    valid_rows = [row for row in rows if _as_float(row.get(metric)) is not None]
    if not valid_rows:
        print(f"No finite values for {metric}; skipping plot.")
        return

    labels = [
        f"{row.get('dataset', '')}\n{row.get('method', '')}"
        for row in valid_rows
    ]
    values = [_as_float(row.get(metric)) for row in valid_rows]

    fig_width = max(8, min(18, len(labels) * 1.2))
    plt.figure(figsize=(fig_width, 4.8))
    plt.bar(range(len(labels)), values, color="#3b82f6")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    plt.ylabel(metric)
    plt.tight_layout()
    out_path = PLOT_DIR / f"{metric}.png"
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"Plot: {out_path.relative_to(PROJECT_ROOT)}")


def _as_float(value: str | None) -> float | None:
    if value in ("", None):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if number != number:
        return None
    return number


if __name__ == "__main__":
    sys.exit(main())
