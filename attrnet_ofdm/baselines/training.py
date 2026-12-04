"""Shared data, metric, and reproducibility helpers for PyTorch baselines."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from attrnet_ofdm.data import SavedOFDMDataset


class LabeledDataset(Dataset):
    """Expose each saved sample's SNR label alongside its input and target."""

    def __init__(self, dataset: SavedOFDMDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        x, y = self.dataset[index]
        return x, y, torch.tensor(float(self.dataset.snr_db[index]), dtype=torch.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_by_snr(model, loader, device: torch.device, max_batches: int | None = None) -> list[dict[str, float | int]]:
    """Compute complex MSE and mean per-sample NMSE, grouped by SNR."""
    model.eval()
    totals: dict[float, dict[str, float | int]] = {}
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        x, target = batch[0].to(device), batch[1].to(device)
        snrs = batch[2].detach().cpu().numpy() if len(batch) > 2 else np.zeros(len(x))
        prediction = model(x)
        error = (prediction - target).square().sum(dim=1)
        target_power = target.square().sum(dim=1)
        per_sample_mse = error.mean(dim=(1, 2))
        per_sample_nmse = error.sum(dim=(1, 2)) / target_power.sum(dim=(1, 2)).clamp_min(1e-12)
        for index, snr in enumerate(snrs):
            row = totals.setdefault(float(snr), {"mse_sum": 0.0, "nmse_sum": 0.0, "samples": 0})
            row["mse_sum"] = float(row["mse_sum"]) + float(per_sample_mse[index].item())
            row["nmse_sum"] = float(row["nmse_sum"]) + float(per_sample_nmse[index].item())
            row["samples"] = int(row["samples"]) + 1

    rows: list[dict[str, float | int]] = []
    for snr, values in sorted(totals.items()):
        count = int(values["samples"])
        mse = float(values["mse_sum"]) / count
        nmse = float(values["nmse_sum"]) / count
        rows.append({"snr_db": snr, "mse": mse, "nmse": nmse, "nmse_db": 10.0 * np.log10(max(nmse, 1e-30)), "samples": count})
    return rows


def aggregate_rows(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    """Sample-weighted aggregate metrics across all evaluated SNR groups."""
    count = sum(int(row["samples"]) for row in rows)
    if count == 0:
        raise ValueError("No samples were evaluated")
    mse = sum(float(row["mse"]) * int(row["samples"]) for row in rows) / count
    nmse = sum(float(row["nmse"]) * int(row["samples"]) for row in rows) / count
    return {"mse": mse, "nmse": nmse, "nmse_db": 10.0 * np.log10(max(nmse, 1e-30)), "samples": count}


def default_data_dir(pilots: int) -> Path:
    return Path("data") / f"matlab_epa7_{pilots}pilots"


def pilot_coords_from_manifest(manifest: dict) -> np.ndarray:
    """Return pilot ``(frequency,time)`` coordinates in compact-grid order."""
    config = manifest["pilot_configuration"]
    frequencies = np.asarray(config["frequency_indices_matlab_one_based"], dtype=np.int64) - 1
    times = np.asarray(config["time_indices_matlab_one_based"], dtype=np.int64) - 1
    return np.asarray([(f, t) for f in frequencies for t in times], dtype=np.int64)
