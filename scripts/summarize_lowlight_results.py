"""Combine low-light robustness summaries and plot key stress-test metrics."""

from __future__ import annotations

import csv
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
PLOT_DIR = PROJECT_ROOT / "outputs" / "images" / "lowlight_eval_plots"
OUT_PATH = LOG_DIR / "lowlight_summary_all.csv"


def main() -> None:
    summary_paths = sorted(
        path
        for path in LOG_DIR.glob("lowlight_*_summary.csv")
        if path.name != "lowlight_summary_all.csv"
    )
    if not summary_paths:
        print("No low-light summary CSVs found under outputs/logs/.")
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

    print(f"Combined low-light summary: {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print_table(rows)
    make_plots(rows)


def print_table(rows: list[dict[str, str]]) -> None:
    columns = [
        "dataset",
        "method",
        "variant",
        "severity",
        "selected_rate",
        "mean_luminance",
        "mean_paired_centerline_delta",
        "mean_paired_bottom_delta",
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
    for metric in (
        "selected_rate",
        "mean_paired_centerline_delta",
        "mean_paired_bottom_delta",
        "mean_runtime_ms",
    ):
        plot_severity_metric(rows, metric, plt)
    plot_method_comparison_severity3(rows, plt)


def plot_severity_metric(rows: list[dict[str, str]], metric: str, plt) -> None:
    filtered = [
        row
        for row in rows
        if row.get("variant", "").startswith("lowlight_s")
        and not row.get("variant", "").endswith("_clahe")
        and _as_float(row.get(metric)) is not None
    ]
    if not filtered:
        print(f"No finite values for {metric}; skipping plot.")
        return

    labels = []
    values = []
    for row in filtered:
        labels.append(f"{row.get('dataset','')}\n{row.get('method','')}\ns{row.get('severity','')}")
        values.append(_as_float(row.get(metric)))

    plt.figure(figsize=(max(10, min(24, len(labels) * 0.55)), 5.0))
    plt.bar(range(len(labels)), values, color="#2563eb")
    plt.xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=7)
    plt.ylabel(metric)
    plt.tight_layout()
    out_path = PLOT_DIR / f"severity_vs_{metric}.png"
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"Plot: {out_path.relative_to(PROJECT_ROOT)}")


def plot_method_comparison_severity3(rows: list[dict[str, str]], plt) -> None:
    filtered = [
        row
        for row in rows
        if row.get("severity") == "3"
        and row.get("variant") == "lowlight_s3"
        and _as_float(row.get("mean_paired_centerline_delta")) is not None
    ]
    if not filtered:
        print("No severity-3 paired centerline values; skipping method comparison plot.")
        return

    labels = [f"{row.get('dataset','')}\n{row.get('method','')}" for row in filtered]
    values = [_as_float(row.get("mean_paired_centerline_delta")) for row in filtered]
    plt.figure(figsize=(max(8, min(18, len(labels) * 0.8)), 4.8))
    plt.bar(range(len(labels)), values, color="#dc2626")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    plt.ylabel("mean_paired_centerline_delta")
    plt.title("Method comparison under severity 3")
    plt.tight_layout()
    out_path = PLOT_DIR / "method_comparison_severity3.png"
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
    main()
