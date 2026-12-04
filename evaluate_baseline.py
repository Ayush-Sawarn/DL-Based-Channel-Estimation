"""Evaluate a trained baseline checkpoint on a saved dataset split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from attrnet_ofdm.baselines.channelnet import ChannelNet
from attrnet_ofdm.baselines.channelformer import Channelformer
from attrnet_ofdm.baselines.reesnet import ReEsNet
from attrnet_ofdm.baselines.training import LabeledDataset, default_data_dir, evaluate_by_snr, aggregate_rows
from attrnet_ofdm.data import SavedOFDMDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    pilots = int(checkpoint["pilots"])
    data_dir = args.data_dir or default_data_dir(pilots)
    dataset = LabeledDataset(SavedOFDMDataset(data_dir, args.split))
    if dataset.dataset.pilots != pilots:
        parser.error(f"Checkpoint expects {pilots} pilots but dataset manifest has {dataset.dataset.pilots}")
    config = checkpoint["model_config"]
    if checkpoint["model"] == "reesnet":
        model = ReEsNet(**config).to(device)
    elif checkpoint["model"] == "channelnet":
        model = ChannelNet(**config).to(device)
    elif checkpoint["model"] == "channelformer":
        model = Channelformer(**config).to(device)
    else:
        parser.error(f"Unsupported baseline model in checkpoint: {checkpoint['model']}")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    batch_size = max(1, args.batch_size // 2) if checkpoint["model"] == "channelnet" else args.batch_size
    rows = evaluate_by_snr(model, DataLoader(dataset, batch_size=batch_size, shuffle=False), device)
    output = args.output or args.checkpoint.parent / f"{args.split}_metrics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["snr_db", "mse", "nmse", "nmse_db", "samples"])
        writer.writeheader()
        writer.writerows(rows)
    aggregate = aggregate_rows(rows)
    print(f"checkpoint: {args.checkpoint}; data: {data_dir} ({args.split}); device={device}")
    print("snr_db,mse,nmse,nmse_db,samples")
    for row in rows:
        print(f"{row['snr_db']:g},{row['mse']:.8g},{row['nmse']:.8g},{row['nmse_db']:.6g},{row['samples']}")
    print(f"overall_mse={aggregate['mse']:.8g}; overall_nmse={aggregate['nmse']:.8g}")
    print(f"metrics_csv: {output}")


if __name__ == "__main__":
    main()
