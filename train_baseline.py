"""Train ReEsNet, two-stage ChannelNet, or offline Channelformer."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from attrnet_ofdm.baselines.channelnet import ChannelNet, parameter_count as channelnet_parameter_count
from attrnet_ofdm.baselines.channelformer import Channelformer, parameter_count as channelformer_parameter_count
from attrnet_ofdm.baselines.reesnet import ReEsNet, parameter_count as reesnet_parameter_count
from attrnet_ofdm.baselines.training import (
    LabeledDataset,
    default_data_dir,
    evaluate_by_snr,
    pilot_coords_from_manifest,
    seed_all,
)
from attrnet_ofdm.data import SavedOFDMDataset


class SRCNNStage(nn.Module):
    """Expose ChannelNet's first stage using the common complex metric helper."""

    def __init__(self, channelnet: ChannelNet) -> None:
        super().__init__()
        self.channelnet = channelnet

    def forward(self, compact_ls: torch.Tensor) -> torch.Tensor:
        batch = compact_ls.shape[0]
        interpolated = self.channelnet.interpolate(compact_ls)
        scalar_images = self.channelnet.scalar_images(interpolated)
        output = self.channelnet.srcnn(scalar_images)
        return output.reshape(batch, 2, *self.channelnet.output_shape)


def write_metrics(path: Path, rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    fields = ["snr_db", "mse", "nmse", "nmse_db", "samples"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    n = sum(int(row["samples"]) for row in rows)
    aggregate = {
        "mse": sum(float(row["mse"]) * int(row["samples"]) for row in rows) / n,
        "nmse": sum(float(row["nmse"]) * int(row["samples"]) for row in rows) / n,
        "samples": n,
    }
    aggregate["nmse_db"] = 10.0 * np.log10(max(float(aggregate["nmse"]), 1e-30))
    return aggregate


def train_channelnet_stage(
    *, stage: str, model: ChannelNet, loader: DataLoader, validation_loader: DataLoader,
    optimizer: torch.optim.Optimizer, epochs: int, device: torch.device, output: Path,
    log_rows: list[dict[str, float | int | str]], max_train_batches: int | None,
    max_validation_batches: int | None,
) -> tuple[float, list[dict[str, float | int | str]]]:
    """Train SRCNN or DnCNN as a separate validation-selected stage."""
    best_validation = float("inf")
    stage_rows: list[dict[str, float | int | str]] = []
    validation_model: nn.Module = SRCNNStage(model) if stage == "srcnn" else model

    for epoch in range(1, epochs + 1):
        model.srcnn.eval() if stage == "dncnn" else model.srcnn.train()
        model.dncnn.train(stage == "dncnn")
        epoch_start = time.perf_counter()
        total_loss, sample_count = 0.0, 0
        for batch_index, batch in enumerate(loader):
            if max_train_batches is not None and batch_index >= max_train_batches:
                break
            x, target = batch[0].to(device), batch[1].to(device)
            scalar_target = model.scalar_images(target)
            optimizer.zero_grad(set_to_none=True)
            if stage == "srcnn":
                scalar_input = model.scalar_images(model.interpolate(x))
                prediction = model.srcnn(scalar_input)
            else:
                with torch.no_grad():
                    scalar_input = model.srcnn(model.scalar_images(model.interpolate(x)))
                prediction = model.dncnn(scalar_input)
            # The separate grayscale-component loss is multiplied by two to
            # match the project's sum(real_error^2, imag_error^2) convention.
            loss = 2.0 * F.mse_loss(prediction, scalar_target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {stage} loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(x)
            sample_count += len(x)

        if sample_count == 0:
            raise RuntimeError(f"No training batches processed during ChannelNet {stage} stage")
        validation_rows = evaluate_by_snr(
            validation_model, validation_loader, device, max_validation_batches
        )
        validation_mse = float(np.mean([float(row["mse"]) for row in validation_rows]))
        train_mse = total_loss / sample_count
        duration = time.perf_counter() - epoch_start
        is_best = validation_mse < best_validation
        if is_best:
            best_validation = validation_mse
            filename = "srcnn_best.pt" if stage == "srcnn" else "best.pt"
            state = model.srcnn.state_dict() if stage == "srcnn" else model.dncnn.state_dict()
            torch.save({"state_dict": state, "stage": stage, "validation_mse": best_validation}, output / filename)
        record = {
            "stage": stage,
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": validation_mse,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": duration,
            "best_checkpoint": int(is_best),
        }
        stage_rows.append(record)
        log_rows.append(record)
        print(f"{stage} epoch {epoch:03d}/{epochs}: train_mse={train_mse:.7g} validation_mse={validation_mse:.7g} seconds={duration:.1f}{' *' if is_best else ''}")

    return best_validation, stage_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["reesnet", "channelnet", "channelformer"], default="reesnet")
    parser.add_argument("--pilots", type=int, choices=[24, 48], required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100, help="Epochs per model; ChannelNet applies this separately to SRCNN and DnCNN.")
    parser.add_argument("--batch-size", type=int, default=128, help="For ChannelNet, number of grayscale component images per batch.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional short-run sanity check.")
    parser.add_argument("--max-validation-batches", type=int, default=None, help="Optional short-run sanity check.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be greater than zero")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")

    seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    data_dir = args.data_dir or default_data_dir(args.pilots)
    train_data = SavedOFDMDataset(data_dir, "train")
    val_data = LabeledDataset(SavedOFDMDataset(data_dir, "validation"))
    test_data = LabeledDataset(SavedOFDMDataset(data_dir, "test"))
    if train_data.pilots != args.pilots:
        parser.error(f"--pilots={args.pilots} does not match dataset manifest ({train_data.pilots})")
    input_shape = tuple(int(v) for v in train_data.x.shape[-2:])
    args.output.mkdir(parents=True, exist_ok=True)
    component_batch_size = max(1, args.batch_size // 2) if args.model == "channelnet" else args.batch_size
    loaders = {
        "train": DataLoader(train_data, batch_size=component_batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "validation": DataLoader(val_data, batch_size=component_batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(test_data, batch_size=component_batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
    }
    history: list[dict[str, float | int | str]] = []
    started = time.perf_counter()

    if args.model == "reesnet":
        model: nn.Module = ReEsNet(input_shape=input_shape).to(device)
        parameter_count = reesnet_parameter_count(model)
        model_config = {
            "input_shape": list(input_shape), "output_shape": [72, 14],
            "num_filters": model.num_filters, "num_res_blocks": model.num_res_blocks,
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best_validation = float("inf")
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_start = time.perf_counter()
            total_loss, sample_count = 0.0, 0
            for batch_index, (x, target) in enumerate(loaders["train"]):
                if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                    break
                x, target = x.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = (model(x) - target).square().sum(dim=1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(x)
                sample_count += len(x)
            if not sample_count:
                raise RuntimeError("No training batches were processed")
            validation_rows = evaluate_by_snr(model, loaders["validation"], device, args.max_validation_batches)
            validation_mse = float(np.mean([float(row["mse"]) for row in validation_rows]))
            duration = time.perf_counter() - epoch_start
            is_best = validation_mse < best_validation
            if is_best:
                best_validation = validation_mse
                torch.save({
                    "state_dict": model.state_dict(), "model": args.model,
                    "model_config": model_config, "pilots": args.pilots,
                    "seed": args.seed, "validation_mse": best_validation,
                    "parameter_count": parameter_count,
                }, args.output / "best.pt")
            history.append({"stage": "single", "epoch": epoch, "train_mse": total_loss / sample_count, "validation_mse": validation_mse, "learning_rate": optimizer.param_groups[0]["lr"], "epoch_seconds": duration, "best_checkpoint": int(is_best)})
            print(f"epoch {epoch:03d}/{args.epochs}: train_mse={total_loss/sample_count:.7g} validation_mse={validation_mse:.7g} seconds={duration:.1f}{' *' if is_best else ''}")
    elif args.model == "channelnet":
        coords = pilot_coords_from_manifest(train_data.manifest)
        model = ChannelNet(coords, input_shape).to(device)
        parameter_count = channelnet_parameter_count(model)
        model_config = {
            "input_shape": list(input_shape), "output_shape": [72, 14],
            "pilot_coords": coords.tolist(),
        }
        scalar_batch = component_batch_size * 2
        print(f"ChannelNet component-image batch={scalar_batch}; two grayscale channels per complex example")
        srcnn_optimizer = torch.optim.Adam(model.srcnn.parameters(), lr=args.learning_rate)
        srcnn_best, _ = train_channelnet_stage(
            stage="srcnn", model=model, loader=loaders["train"],
            validation_loader=loaders["validation"], optimizer=srcnn_optimizer,
            epochs=args.epochs, device=device, output=args.output, log_rows=history,
            max_train_batches=args.max_train_batches,
            max_validation_batches=args.max_validation_batches,
        )
        srcnn_checkpoint = torch.load(args.output / "srcnn_best.pt", map_location=device, weights_only=False)
        model.srcnn.load_state_dict(srcnn_checkpoint["state_dict"])
        for parameter in model.srcnn.parameters():
            parameter.requires_grad_(False)
        model.srcnn.eval()
        dncnn_optimizer = torch.optim.Adam(model.dncnn.parameters(), lr=args.learning_rate)
        best_validation, _ = train_channelnet_stage(
            stage="dncnn", model=model, loader=loaders["train"],
            validation_loader=loaders["validation"], optimizer=dncnn_optimizer,
            epochs=args.epochs, device=device, output=args.output, log_rows=history,
            max_train_batches=args.max_train_batches,
            max_validation_batches=args.max_validation_batches,
        )
        (args.output / "srcnn_stage_validation.json").write_text(json.dumps({"best_validation_mse": srcnn_best}, indent=2), encoding="utf-8")
        # Rebuild a checkpoint with the complete pipeline configuration.
        best_dncnn = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
        model.dncnn.load_state_dict(best_dncnn["state_dict"])
        best_dncnn.update({
            "model": args.model, "model_config": model_config, "pilots": args.pilots,
            "seed": args.seed, "parameter_count": parameter_count,
            "srcnn_state_dict": model.srcnn.state_dict(),
            "state_dict": model.state_dict(),
        })
        torch.save(best_dncnn, args.output / "best.pt")
    else:
        model = Channelformer(input_shape=input_shape).to(device)
        parameter_count = channelformer_parameter_count(model)
        model_config = {
            "input_shape": list(input_shape), "output_shape": [72, 14],
            "num_heads": model.num_heads, "encoder_features": 5,
            "decoder_features": 12, "num_res_blocks": 3, "kernel_size": 5,
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best_validation = float("inf")
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_start = time.perf_counter()
            total_loss, sample_count = 0.0, 0
            for batch_index, (x, target) in enumerate(loaders["train"]):
                if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                    break
                x, target = x.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = (model(x) - target).square().sum(dim=1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(x)
                sample_count += len(x)
            if not sample_count:
                raise RuntimeError("No training batches were processed")
            validation_rows = evaluate_by_snr(model, loaders["validation"], device, args.max_validation_batches)
            validation_mse = float(np.mean([float(row["mse"]) for row in validation_rows]))
            duration = time.perf_counter() - epoch_start
            is_best = validation_mse < best_validation
            if is_best:
                best_validation = validation_mse
                torch.save({
                    "state_dict": model.state_dict(), "model": args.model,
                    "model_config": model_config, "pilots": args.pilots,
                    "seed": args.seed, "validation_mse": best_validation,
                    "parameter_count": parameter_count,
                }, args.output / "best.pt")
            history.append({"stage": "single", "epoch": epoch, "train_mse": total_loss / sample_count, "validation_mse": validation_mse, "learning_rate": optimizer.param_groups[0]["lr"], "epoch_seconds": duration, "best_checkpoint": int(is_best)})
            print(f"epoch {epoch:03d}/{args.epochs}: train_mse={total_loss/sample_count:.7g} validation_mse={validation_mse:.7g} seconds={duration:.1f}{' *' if is_best else ''}")

    config = {
        "model": args.model, "pilots": args.pilots, "data_dir": str(data_dir),
        "input_shape": list(input_shape), "output_shape": [72, 14],
        "model_config": model_config, "epochs_per_stage": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "optimizer": "Adam", "seed": args.seed, "device": str(device),
        "parameter_count": parameter_count,
        "validation_selection": "unweighted mean of per-SNR complex MSE",
        "training_seconds": time.perf_counter() - started,
        "best_validation_mse": best_validation,
        "reference": "See BASELINES.md for architecture sources and adaptations.",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "model_summary.txt").write_text(
        f"{model}\n\nTrainable parameters: {parameter_count:,}\n"
        f"Input: [B,2,{input_shape[0]},{input_shape[1]}]\nOutput: [B,2,72,14]\n",
        encoding="utf-8",
    )
    with (args.output / "training_log.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["stage", "epoch", "train_mse", "validation_mse", "learning_rate", "epoch_seconds", "best_checkpoint"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    if args.model == "reesnet":
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    test_rows = evaluate_by_snr(model, loaders["test"], device)
    aggregate = write_metrics(args.output / "test_metrics.csv", test_rows)
    print(f"device={device}; model={args.model}; parameters={parameter_count:,}; best_validation_mse={best_validation:.7g}")
    print("snr_db,mse,nmse,nmse_db,samples")
    for row in test_rows:
        print(f"{row['snr_db']:g},{row['mse']:.8g},{row['nmse']:.8g},{row['nmse_db']:.6g},{row['samples']}")
    print(f"overall_mse={aggregate['mse']:.8g}; overall_nmse={aggregate['nmse']:.8g}")
    print(f"checkpoint={args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
