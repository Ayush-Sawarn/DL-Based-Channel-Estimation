"""Evaluate EPA7-trained PACE-Net checkpoints on EPA2, EPA4, and EPA7 test sets."""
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

from attrnet_ofdm.pacenet import PACEConfig, PACENet, to_pilot_tokens


SCENARIOS = ("EPA2", "EPA4", "EPA7")
FIELDS = ("scenario", "model", "pilot_count", "snr_db", "mse", "nmse", "nmse_db", "samples", "checkpoint", "mat_file")


def matlab_array_to_torch(array: h5py.Dataset, start: int, end: int, kind: str) -> torch.Tensor:
    """Convert MATLAB v7.3 arrays from reversed HDF5 axes to PyTorch layout."""
    raw = np.asarray(array[:, :, :, start:end], dtype=np.float32)
    # HDF5 view of X_LS is [pilot_time,pilot_frequency,real_imag,sample];
    # H_TRUE is [symbol,subcarrier,real_imag,sample].
    converted = np.transpose(raw, (3, 2, 1, 0))
    if kind not in {"x", "y"}:
        raise ValueError(f"Unknown array kind: {kind}")
    return torch.from_numpy(np.ascontiguousarray(converted))


def snr_ranges(snr_dataset: h5py.Dataset) -> list[tuple[float, int, int]]:
    snrs = np.asarray(snr_dataset).reshape(-1)
    if not len(snrs):
        raise ValueError("Robustness MAT file has no SNR labels.")
    ranges = []
    start = 0
    for index in range(1, len(snrs) + 1):
        if index == len(snrs) or snrs[index] != snrs[start]:
            if np.any(snrs[start:index] != snrs[start]):
                raise ValueError("Expected each SNR value in one contiguous range.")
            ranges.append((float(snrs[start]), start, index))
            start = index
    return ranges


@torch.inference_mode()
def evaluate_checkpoint(checkpoint_path: Path, data_dir: Path, batch_size: int, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    pilot_count = int(checkpoint["pilots"])
    config = PACEConfig(**checkpoint["config"])
    model = PACENet(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    coords = np.asarray(checkpoint["pilot_coords"], dtype=np.int64)
    expected_pf = pilot_count // 4
    rows = []

    for scenario in SCENARIOS:
        mat_path = data_dir / f"{scenario}_{pilot_count}.mat"
        if not mat_path.is_file():
            raise FileNotFoundError(f"Missing {mat_path}; robustness data for all scenarios is required.")
        with h5py.File(mat_path, "r") as h5:
            required = {"X_LS", "H_TRUE", "SNR_DB", "metadata"}
            missing = required - set(h5.keys())
            if missing:
                raise ValueError(f"{mat_path} missing fields: {sorted(missing)}")
            x_data, y_data = h5["X_LS"], h5["H_TRUE"]
            if tuple(x_data.shape[:3]) != (4, expected_pf, 2):
                raise ValueError(f"Unexpected X_LS dimensions in {mat_path}: {x_data.shape}")
            if tuple(y_data.shape[:3]) != (14, 72, 2):
                raise ValueError(f"Unexpected H_TRUE dimensions in {mat_path}: {y_data.shape}")
            metadata = h5["metadata"]
            metadata_pilots = int(np.asarray(metadata["pilotCount"]).squeeze())
            frequency_rows = np.asarray(metadata["pilotRowsMatlabOneBased"]).reshape(-1) - 1
            columns = np.asarray(metadata["pilotColumnsMatlabOneBased"]).reshape(-1) - 1
            file_coords = np.asarray([(f, t) for f in frequency_rows for t in columns], dtype=np.int64)
            if metadata_pilots != pilot_count or not np.array_equal(file_coords, coords):
                raise ValueError(f"Pilot metadata in {mat_path} does not match checkpoint coordinates.")

            print(f"Evaluating {checkpoint_path} on {mat_path}")
            for snr_db, start, end in snr_ranges(h5["SNR_DB"]):
                error_sum = 0.0
                nmse_sum = 0.0
                count = 0
                for batch_start in range(start, end, batch_size):
                    batch_end = min(batch_start + batch_size, end)
                    x = matlab_array_to_torch(x_data, batch_start, batch_end, "x").to(device)
                    target = matlab_array_to_torch(y_data, batch_start, batch_end, "y").to(device)
                    values, pilot_coords, pad = to_pilot_tokens(x, coords)
                    prediction = model(values, pilot_coords, pad)
                    squared_error = (prediction - target).square().sum(dim=1)
                    target_power = target.square().sum(dim=1)
                    sample_mse = squared_error.mean(dim=(1, 2))
                    sample_nmse = squared_error.sum(dim=(1, 2)) / target_power.sum(dim=(1, 2)).clamp_min(1e-12)
                    error_sum += float(sample_mse.sum().item())
                    nmse_sum += float(sample_nmse.sum().item())
                    count += batch_end - batch_start

                mse = error_sum / count
                nmse = nmse_sum / count
                rows.append({
                    "scenario": scenario,
                    "model": "PACE-Net",
                    "pilot_count": pilot_count,
                    "snr_db": snr_db,
                    "mse": f"{mse:.10g}",
                    "nmse": f"{nmse:.10g}",
                    "nmse_db": f"{10.0 * np.log10(max(nmse, 1e-30)):.8g}",
                    "samples": count,
                    "checkpoint": str(checkpoint_path),
                    "mat_file": str(mat_path),
                })
                print(f"  {snr_db:g} dB: MSE={mse:.8g}; NMSE={nmse:.8g}; samples={count}")
    return rows


def save_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def save_plots(rows, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {"EPA2": "tab:blue", "EPA4": "tab:orange", "EPA7": "tab:green"}
    for pilots in sorted({int(row["pilot_count"]) for row in rows}):
        figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
        for scenario in SCENARIOS:
            subset = sorted(
                (row for row in rows if int(row["pilot_count"]) == pilots and row["scenario"] == scenario),
                key=lambda row: float(row["snr_db"]),
            )
            if subset:
                axis.semilogy(
                    [float(row["snr_db"]) for row in subset],
                    [float(row["mse"]) for row in subset],
                    marker="o", linewidth=2, color=colors[scenario], label=scenario,
                )
        axis.set_xticks([0, 5, 10, 15, 20])
        axis.set_xlabel("SNR (dB)")
        axis.set_ylabel("Test MSE (sum of real and imaginary squared errors)")
        axis.set_title(f"PACE-Net, {pilots} pilots: EPA channel robustness")
        axis.grid(True, which="both", linestyle=":", alpha=0.65)
        axis.legend(title="Test channel")
        figure.savefig(output_dir / f"pacenet_robustness_{pilots}pilots.png", dpi=190)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/robustness"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--results-csv", type=Path, default=Path("results/pacenet_robustness_metrics.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/robustness_figures"))
    args = parser.parse_args()
    for checkpoint in args.checkpoints:
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for checkpoint in args.checkpoints:
        rows.extend(evaluate_checkpoint(checkpoint, args.data_dir, args.batch_size, device))
    save_csv(args.results_csv, rows)
    save_plots(rows, args.figures_dir)
    print(f"device: {device}")
    print(f"metrics CSV: {args.results_csv}")
    print(f"figures: {args.figures_dir}")


if __name__ == "__main__":
    main()
