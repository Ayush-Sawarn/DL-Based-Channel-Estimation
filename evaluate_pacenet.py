"""Evaluate a PACE-Net checkpoint on a saved EPA validation or test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from attrnet_ofdm.data import SavedOFDMDataset
from attrnet_ofdm.pacenet import PACEConfig, PACENet, parameter_count
from train_pacenet import LabeledDataset, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    data_dir = args.data_dir or Path("data") / f"matlab_epa7_{checkpoint['pilots']}pilots"
    dataset = LabeledDataset(SavedOFDMDataset(data_dir, args.split))
    if dataset.dataset.pilots != int(checkpoint["pilots"]):
        parser.error(f"Checkpoint expects {checkpoint['pilots']} pilots but dataset has {dataset.dataset.pilots}.")

    config = PACEConfig(**checkpoint["config"])
    model = PACENet(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    metrics = evaluate(model, loader, checkpoint["pilot_coords"], device)
    report = {
        "checkpoint": str(args.checkpoint),
        "data_dir": str(data_dir),
        "split": args.split,
        "device": str(device),
        "pilot_count": int(checkpoint["pilots"]),
        "parameters": parameter_count(model),
        "per_snr": metrics,
    }
    output = args.output or args.checkpoint.parent / f"{args.split}_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"checkpoint: {args.checkpoint}")
    print(f"data: {data_dir} ({args.split}, {len(dataset):,} samples); device={device}")
    print("snr_db,mse,nmse,nmse_db,resource_elements")
    for snr, row in metrics.items():
        print(f"{snr:g},{row['mse']:.8g},{row['nmse']:.8g},{row['nmse_db']:.6g},{row['resource_elements']}")
    print(f"metrics JSON: {output}")


if __name__ == "__main__":
    main()
