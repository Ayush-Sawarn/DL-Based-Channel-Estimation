"""Evaluate existing EPA-7 AttRNet checkpoints on channel-mismatch test sets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from attrnet_ofdm.model import AttRNet


SCENARIOS = ("EPA2", "EPA4", "EPA7")
FIELDS = ("scenario", "model", "pilot_count", "snr_db", "mse", "nmse", "nmse_db", "samples", "checkpoint", "mat_file")


def matlab_array_to_torch(array: h5py.Dataset, start: int, end: int, kind: str) -> torch.Tensor:
    """Read a sample range and convert MATLAB's reversed HDF5 axes to NCHW."""
    raw = np.asarray(array[:, :, :, start:end], dtype=np.float32)
    if kind == "x":
        # MATLAB/HDF5: [pilot_time, pilot_frequency, real_imag, sample]
        converted = np.transpose(raw, (3, 2, 1, 0))
    elif kind == "y":
        # MATLAB/HDF5: [symbol, subcarrier, real_imag, sample]
        converted = np.transpose(raw, (3, 2, 1, 0))
    else:
        raise ValueError(f"Unknown array kind: {kind}")
    return torch.from_numpy(np.ascontiguousarray(converted))


def snr_ranges(snr_dataset: h5py.Dataset) -> list[tuple[float, int, int]]:
    snrs = np.asarray(snr_dataset).reshape(-1)
    if not len(snrs):
        raise ValueError("Robustness MAT file contains no SNR labels.")
    ranges: list[tuple[float, int, int]] = []
    start = 0
    for index in range(1, len(snrs) + 1):
        if index == len(snrs) or snrs[index] != snrs[start]:
            if np.any(snrs[start:index] != snrs[start]):
                raise ValueError("Each SNR must occupy one contiguous range in the robustness MAT file.")
            ranges.append((float(snrs[start]), start, index))
            start = index
    return ranges


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    pilot_count = int(checkpoint["pilots"])
    model = AttRNet(
        checkpoint["model"],
        checkpoint["features"],
        output_kernel=tuple(checkpoint["output_kernel"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model_name = {"fc": "AttRNet-FC", "conv": "AttRNet-Conv"}[checkpoint["model"]]
    rows: list[dict[str, object]] = []

    for scenario in SCENARIOS:
        mat_path = data_dir / f"{scenario}_{pilot_count}.mat"
        if not mat_path.is_file():
            raise FileNotFoundError(
                f"Missing {mat_path}. Generate this robustness test file in MATLAB first."
            )
        with h5py.File(mat_path, "r") as h5:
            required = {"X_LS", "H_TRUE", "SNR_DB", "metadata"}
            missing = required - set(h5.keys())
            if missing:
                raise ValueError(f"{mat_path} is missing {sorted(missing)}")
            x_data, y_data = h5["X_LS"], h5["H_TRUE"]
            if x_data.ndim != 4 or y_data.ndim != 4:
                raise ValueError(f"Unexpected channel array dimensions in {mat_path}")
            expected_pf = pilot_count // 4
            if tuple(x_data.shape[:3]) != (4, expected_pf, 2):
                raise ValueError(
                    f"{mat_path} has HDF5 pilot input dimensions {x_data.shape[:3]}, "
                    f"expected (4, {expected_pf}, 2) for {pilot_count} pilots."
                )
            if tuple(y_data.shape[:3]) != (14, 72, 2):
                raise ValueError(f"{mat_path} target dimensions do not represent a 72x14 complex channel.")

            print(f"Evaluating {checkpoint_path} on {mat_path}")
            for snr_db, start, end in snr_ranges(h5["SNR_DB"]):
                mse_sum = 0.0
                nmse_sum = 0.0
                count = 0
                for batch_start in range(start, end, batch_size):
                    batch_end = min(batch_start + batch_size, end)
                    x = matlab_array_to_torch(x_data, batch_start, batch_end, "x").to(device)
                    y = matlab_array_to_torch(y_data, batch_start, batch_end, "y").to(device)
                    prediction = model(x)
                    squared_error = (prediction - y).square().sum(dim=1)
                    squared_target = y.square().sum(dim=1)
                    per_sample_mse = squared_error.mean(dim=(1, 2))
                    per_sample_nmse = squared_error.sum(dim=(1, 2)) / (
                        squared_target.sum(dim=(1, 2)) + 1e-12
                    )
                    mse_sum += float(per_sample_mse.sum().item())
                    nmse_sum += float(per_sample_nmse.sum().item())
                    count += batch_end - batch_start

                mse_value = mse_sum / count
                nmse_value = nmse_sum / count
                nmse_db = 10.0 * np.log10(nmse_value + 1e-12)
                rows.append({
                    "scenario": scenario,
                    "model": model_name,
                    "pilot_count": pilot_count,
                    "snr_db": snr_db,
                    "mse": f"{mse_value:.10g}",
                    "nmse": f"{nmse_value:.10g}",
                    "nmse_db": f"{nmse_db:.8g}",
                    "samples": count,
                    "checkpoint": str(checkpoint_path),
                    "mat_file": str(mat_path),
                })
                print(f"  {snr_db:g} dB: MSE={mse_value:.8g}; NMSE={nmse_value:.8g}; n={count}")
    return rows


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def save_plots(rows: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted({(str(row["model"]), int(row["pilot_count"])) for row in rows})
    colors = {
        "EPA2": "tab:blue",
        "EPA4": "tab:orange",
        "EPA7": "tab:green",
    }
    for model_name, pilot_count in checkpoints:
        figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
        subset = [
            row for row in rows
            if row["model"] == model_name and int(row["pilot_count"]) == pilot_count
        ]
        for scenario in SCENARIOS:
            scenario_rows = sorted(
                (row for row in subset if row["scenario"] == scenario),
                key=lambda row: float(row["snr_db"]),
            )
            if scenario_rows:
                axis.semilogy(
                    [float(row["snr_db"]) for row in scenario_rows],
                    [float(row["mse"]) for row in scenario_rows],
                    marker="o",
                    linewidth=2,
                    color=colors[scenario],
                    label=scenario,
                )
        axis.set_xlabel("SNR (dB)")
        axis.set_ylabel("MSE")
        axis.set_title(f"{model_name}, {pilot_count} pilots: channel robustness")
        axis.grid(True, which="both", linestyle=":", alpha=0.65)
        axis.legend(title="Test channel")
        model_tag = "fc" if model_name == "AttRNet-FC" else "conv"
        figure.savefig(output_dir / f"robustness_{model_tag}_{pilot_count}pilots.png", dpi=180)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/robustness"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--results-csv", type=Path, default=Path("results/robustness_metrics.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/robustness_figures"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, object]] = []
    for checkpoint in args.checkpoints:
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
        rows.extend(evaluate_checkpoint(checkpoint, args.data_dir, args.batch_size, device))
    save_csv(args.results_csv, rows)
    save_plots(rows, args.figures_dir)
    print(f"device: {device}")
    print(f"metrics CSV: {args.results_csv}")
    print(f"figures: {args.figures_dir}")


if __name__ == "__main__":
    main()
