"""Create per-pilot-budget EPA7 MSE CSVs and combined comparison plots."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
MODELS = (
    ("channelnet_mse", "ChannelNet", "P-"),
    ("reesnet_mse", "ReEsNet", "o-"),
    ("channelformer_mse", "Channelformer", "v-"),
    ("attrnet_fc_mse", "AttRNet-FC", "s--"),
    ("attrnet_conv_mse", "AttRNet-Conv", "^:"),
    ("pacenet_mse", "PACE-Net", "D-"),
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required metrics file not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_budget_rows(pilots: int) -> list[dict[str, float | int]]:
    comparison_path = ROOT / "results" / f"pacenet_vs_attrnet_{pilots}pilots.csv"
    reesnet_path = ROOT / "runs" / "baselines" / f"reesnet_{pilots}_seed2025" / "test_metrics.csv"
    channelnet_path = ROOT / "runs" / "baselines" / f"channelnet_{pilots}_seed2025" / "test_metrics.csv"
    channelformer_path = ROOT / "runs" / "baselines" / f"channelformer_{pilots}_seed2025" / "test_metrics.csv"
    if not channelnet_path.is_file():
        raise FileNotFoundError(
            f"Completed ChannelNet test metrics not found: {channelnet_path}. "
            "Wait for the current training run to finish before regenerating the comparison."
        )
    comparison_rows = read_rows(comparison_path)
    reesnet_rows = read_rows(reesnet_path)
    channelnet_rows = read_rows(channelnet_path)
    channelformer_rows = read_rows(channelformer_path)

    comparison_by_snr = {float(row["snr_db"]): row for row in comparison_rows}
    reesnet_by_snr = {float(row["snr_db"]): row for row in reesnet_rows}
    channelnet_by_snr = {float(row["snr_db"]): row for row in channelnet_rows}
    channelformer_by_snr = {float(row["snr_db"]): row for row in channelformer_rows}
    if (not comparison_by_snr or set(comparison_by_snr) != set(reesnet_by_snr)
            or set(comparison_by_snr) != set(channelnet_by_snr)
            or set(comparison_by_snr) != set(channelformer_by_snr)):
        raise ValueError(
            f"SNR values do not match between {comparison_path}, {reesnet_path}, "
            f"{channelnet_path}, and {channelformer_path}"
        )

    rows: list[dict[str, float | int]] = []
    for snr in sorted(comparison_by_snr):
        old = comparison_by_snr[snr]
        new = reesnet_by_snr[snr]
        channelnet = channelnet_by_snr[snr]
        channelformer = channelformer_by_snr[snr]
        if any(int(metrics["samples"]) != 800 for metrics in (new, channelnet, channelformer)):
            raise ValueError(
                f"Expected 800 test samples per model at {snr:g} dB; "
                f"ReEsNet={new['samples']}, ChannelNet={channelnet['samples']}, "
                f"Channelformer={channelformer['samples']}"
            )
        rows.append({
            "snr_db": snr,
            "channelnet_mse": float(channelnet["mse"]),
            "reesnet_mse": float(new["mse"]),
            "channelformer_mse": float(channelformer["mse"]),
            "attrnet_fc_mse": float(old["attrnet_fc_mse"]),
            "attrnet_conv_mse": float(old["attrnet_conv_mse"]),
            "pacenet_mse": float(old["pacenet_mse"]),
            "samples_per_model": int(new["samples"]),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["snr_db", "channelnet_mse", "reesnet_mse", "channelformer_mse", "attrnet_fc_mse", "attrnet_conv_mse", "pacenet_mse", "samples_per_model"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "snr_db": f"{row['snr_db']:g}"})


def write_plot(path: Path, pilots: int, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    snrs = [float(row["snr_db"]) for row in rows]
    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for field, label, style in MODELS:
        axis.semilogy(snrs, [float(row[field]) for row in rows], style, linewidth=2, markersize=6, label=label)
    axis.set_xticks(snrs)
    axis.set_xlabel("SNR (dB)")
    axis.set_ylabel("Test complex-channel MSE")
    axis.set_title(f"EPA7 test MSE comparison: {pilots} pilots")
    axis.grid(True, which="both", linestyle=":", alpha=0.65)
    axis.legend()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilots", type=int, nargs="+", choices=[24, 48], default=[24, 48])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "baselines")
    args = parser.parse_args()

    output_dir = args.output_dir
    for pilots in args.pilots:
        rows = load_budget_rows(pilots)
        csv_path = output_dir / f"comparison_{pilots}pilots.csv"
        figure_path = output_dir / "figures" / f"mse_snr_{pilots}pilots.png"
        write_csv(csv_path, rows)
        write_plot(figure_path, pilots, rows)
        print(f"{pilots} pilots: CSV={csv_path}; plot={figure_path}")


if __name__ == "__main__":
    main()
