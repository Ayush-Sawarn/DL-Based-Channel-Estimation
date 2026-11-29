"""Plot the saved 24-pilot PACE-Net and AttRNet test MSE results."""
from __future__ import annotations

import csv
import json
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
ATTNET_CSV = ROOT / "paper_vs_simulation_metrics.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilots", type=int, choices=[12, 16, 24, 48], default=24)
    parser.add_argument("--pace-run", type=Path, default=None, help="PACE-Net run directory. Defaults to runs/pacenet_<pilots>_pace_s_seed2025.")
    args = parser.parse_args()
    pilots = args.pilots
    run_dir = args.pace_run or ROOT / f"runs/pacenet_{pilots}_pace_s_seed2025"
    pace_metrics_path = run_dir / "metrics.json"
    output_csv = ROOT / f"results/pacenet_vs_attrnet_{pilots}pilots.csv"
    output_plot = ROOT / f"results/figures/pacenet_vs_attrnet_{pilots}pilots.png"

    pace_data = json.loads(pace_metrics_path.read_text(encoding="utf-8"))["test_per_snr"]
    pace = {float(snr): float(row["mse"]) for snr, row in pace_data.items()}

    with ATTNET_CSV.open("r", newline="", encoding="utf-8") as stream:
        att_rows = [row for row in csv.DictReader(stream) if int(row["pilot_count"]) == pilots]
    attnet = {
        (float(row["snr_db"]), row["model"]): float(row["simulation_mse"])
        for row in att_rows
    }
    snrs = sorted(pace)
    expected = {(snr, model) for snr in snrs for model in ("AttRNet-FC", "AttRNet-Conv")}
    if set(attnet) != expected:
        raise ValueError("AttRNet CSV does not contain the expected 24-pilot SNR results.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = ["snr_db", "pacenet_mse", "attrnet_fc_mse", "attrnet_conv_mse", "pace_improvement_vs_fc_percent", "pace_improvement_vs_conv_percent"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for snr in snrs:
            fc = attnet[(snr, "AttRNet-FC")]
            conv = attnet[(snr, "AttRNet-Conv")]
            writer.writerow({
                "snr_db": f"{snr:g}",
                "pacenet_mse": f"{pace[snr]:.10g}",
                "attrnet_fc_mse": f"{fc:.10g}",
                "attrnet_conv_mse": f"{conv:.10g}",
                "pace_improvement_vs_fc_percent": f"{100.0 * (fc - pace[snr]) / fc:.4f}",
                "pace_improvement_vs_conv_percent": f"{100.0 * (conv - pace[snr]) / conv:.4f}",
            })

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.semilogy(snrs, [attnet[(s, "AttRNet-FC")] for s in snrs], "o-", linewidth=2, markersize=6, label="AttRNet-FC")
    ax.semilogy(snrs, [attnet[(s, "AttRNet-Conv")] for s in snrs], "s--", linewidth=2, markersize=6, label="AttRNet-Conv")
    ax.semilogy(snrs, [pace[s] for s in snrs], "D-", linewidth=2, markersize=6, label="PACE-Net (pace_s)")
    ax.set_xticks(snrs)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Test MSE (sum of real and imaginary squared errors)")
    ax.set_title(f"{pilots}-pilot EPA7 test-set comparison")
    ax.grid(True, which="both", linestyle=":", alpha=0.65)
    ax.legend()
    fig.savefig(output_plot, dpi=200)
    plt.close(fig)
    print(f"CSV: {output_csv}")
    print(f"plot: {output_plot}")


if __name__ == "__main__":
    main()
