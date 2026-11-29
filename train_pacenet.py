"""Train PACE-Net on the project's saved EPA OFDM splits."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from attrnet_ofdm.data import SavedOFDMDataset
from attrnet_ofdm.pacenet import PACEConfig, PACENet, loss_fn, parameter_count, to_pilot_tokens


class LabeledDataset(Dataset):
    """Add saved SNR labels for validation and test reporting."""

    def __init__(self, dataset: SavedOFDMDataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, torch.tensor(float(self.dataset.snr_db[index]))


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def coords_from_manifest(manifest: dict) -> np.ndarray:
    pilot_config = manifest["pilot_configuration"]
    if "frequency_indices" in pilot_config:
        frequencies = np.asarray(pilot_config["frequency_indices"], dtype=np.int64)
        times = np.asarray(pilot_config["time_indices"], dtype=np.int64)
    else:
        frequencies = np.asarray(pilot_config["frequency_indices_matlab_one_based"], dtype=np.int64) - 1
        times = np.asarray(pilot_config["time_indices_matlab_one_based"], dtype=np.int64) - 1
    # Compact x arrays flatten frequency first, then time, so coordinates must
    # follow precisely the same order.
    return np.asarray([(f, t) for f in frequencies for t in times], dtype=np.int64)


@torch.no_grad()
def evaluate(model, loader, coords, device, max_batches=None):
    model.eval()
    totals: dict[float, list[float]] = {}
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        x, target = batch[0].to(device), batch[1].to(device)
        snrs = batch[2].cpu().numpy() if len(batch) > 2 else np.zeros(len(x))
        values, pilot_coords, pad = to_pilot_tokens(x, coords)
        prediction = model(values, pilot_coords, pad)
        squared_error = (prediction - target).square().sum(dim=1)
        target_power = target.square().sum(dim=1)
        for i, snr in enumerate(snrs):
            row = totals.setdefault(float(snr), [0.0, 0.0, 0])
            row[0] += squared_error[i].sum().item()
            row[1] += target_power[i].sum().item()
            row[2] += squared_error[i].numel()
    return {
        snr: {
            "mse": error / count,
            "nmse": error / max(power, 1e-30),
            "nmse_db": 10.0 * np.log10(max(error / max(power, 1e-30), 1e-30)),
            "resource_elements": count,
        }
        for snr, (error, power, count) in sorted(totals.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilots", type=int, choices=[12, 16, 24, 48], default=24)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--preset", choices=["pace_s", "pace_m"], default="pace_s")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.warmup_epochs < args.epochs:
        parser.error("Require epochs >= 1 and 0 <= warmup-epochs < epochs.")
    if args.learning_rate <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error("Require learning-rate > 0, weight-decay >= 0, and dropout in [0,1).")

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir or Path("data") / f"matlab_epa7_{args.pilots}pilots"
    train_data = SavedOFDMDataset(data_dir, "train")
    validation_data = LabeledDataset(SavedOFDMDataset(data_dir, "validation"))
    test_data = LabeledDataset(SavedOFDMDataset(data_dir, "test"))
    if train_data.pilots != args.pilots:
        parser.error(f"--pilots={args.pilots} differs from dataset manifest ({train_data.pilots}).")
    coords = coords_from_manifest(train_data.manifest)
    if len(coords) != args.pilots:
        parser.error(f"Manifest provides {len(coords)} pilot coordinates for --pilots={args.pilots}.")

    config = PACEConfig.preset(args.preset)
    config.dropout = args.dropout
    output = args.output or Path(f"runs/pacenet_{args.pilots}_{args.preset}_seed{args.seed}")
    output.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = PACENet(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(int(round(args.warmup_epochs * steps_per_epoch)), total_steps - 1)
    best_validation_mse = float("inf")
    history = []
    global_step = 0
    started = time.perf_counter()
    print(f"device={device}; parameters={parameter_count(model):,}; data={data_dir}; pilot_count={len(coords)}")
    print(f"train={len(train_data):,}; validation={len(validation_data):,}; test={len(test_data):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, sample_count = 0.0, 0
        epoch_start = time.perf_counter()
        for x, target in train_loader:
            x, target = x.to(device), target.to(device)
            if global_step < warmup_steps:
                lr_scale = (global_step + 1) / max(warmup_steps, 1)
            else:
                progress = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr_scale = 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * float(lr_scale)
            pilot_values, pilot_coords, pad = to_pilot_tokens(x, coords)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(pilot_values, pilot_coords, pad), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            sample_count += len(x)
            global_step += 1

        validation_metrics = evaluate(model, validation_loader, coords, device)
        validation_mse = float(np.mean([row["mse"] for row in validation_metrics.values()]))
        train_mse = total_loss / sample_count
        duration = time.perf_counter() - epoch_start
        history.append({"epoch": epoch, "train_mse": train_mse, "validation_mse": validation_mse, "seconds": duration})
        print(f"epoch {epoch:03d}/{args.epochs}: train_mse={train_mse:.7g} validation_mse={validation_mse:.7g} seconds={duration:.1f}")
        if validation_mse < best_validation_mse:
            best_validation_mse = validation_mse
            torch.save({
                "state_dict": model.state_dict(),
                "config": config.__dict__,
                "pilots": args.pilots,
                "seed": args.seed,
                "validation_mse": best_validation_mse,
                "pilot_coords": coords.tolist(),
            }, output / "best.pt")

    (output / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    run_config = {**vars(args), "config": config.__dict__, "optimizer": "AdamW", "scheduler": "linear_warmup_then_cosine", "pilot_coords": coords.tolist(), "parameter_count": parameter_count(model), "data_dir": str(data_dir), "training_seconds": time.perf_counter() - started}
    (output / "config.json").write_text(json.dumps(run_config, default=str, indent=2), encoding="utf-8")

    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = evaluate(model, test_loader, coords, device)
    (output / "metrics.json").write_text(json.dumps({"test_per_snr": test_metrics, "best_validation_mse": best_validation_mse}, indent=2), encoding="utf-8")
    print(f"best validation MSE: {best_validation_mse:.7g}; test metrics: {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
