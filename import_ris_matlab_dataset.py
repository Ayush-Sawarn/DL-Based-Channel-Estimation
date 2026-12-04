"""Convert the MATLAB RIS-OFDM v7.3 dataset to PACENet split files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def read_indices(h5: h5py.File, key: str) -> np.ndarray:
    indices = np.asarray(h5[key]).reshape(-1).astype(np.int64) - 1
    if np.any(indices < 0):
        raise ValueError(f"{key} contains invalid MATLAB indices")
    return indices


def take_samples(dataset: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
    """Read arbitrary sample indices along the last HDF5 axis, preserving order."""
    order = np.argsort(indices)
    sorted_values = dataset[..., indices[order]]
    inverse = np.argsort(order)
    return sorted_values[..., inverse]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not args.mat_file.is_file():
        parser.error(f"MATLAB file not found: {args.mat_file}")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory is not empty: {args.output}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.mat_file, "r") as h5:
        required = {"X_LS", "H_TRUE", "SNR_DB", "trainIdx", "valIdx", "testIdx", "meta"}
        missing = required - set(h5.keys())
        if missing:
            raise ValueError(f"Unsupported RIS dataset; missing {sorted(missing)}")

        x_src, y_src, snr_src = h5["X_LS"], h5["H_TRUE"], h5["SNR_DB"]
        if x_src.ndim != 4 or y_src.ndim != 4 or y_src.shape[:3] != (14, 72, 2):
            raise ValueError("Expected MATLAB v7.3 RIS arrays X_LS and H_TRUE for a 72x14 grid")
        pf = np.asarray(h5["meta/pf"]).reshape(-1).astype(int)
        pt = np.asarray(h5["meta/pt"]).reshape(-1).astype(int)
        if x_src.shape[:3] != (len(pt), len(pf), 2):
            raise ValueError("X_LS dimensions do not match meta.pf and meta.pt")

        split_info = {}
        for split, index_key in (("train", "trainIdx"), ("validation", "valIdx"), ("test", "testIdx")):
            indices = read_indices(h5, index_key)
            x_shape = (len(indices), 2, len(pf), len(pt))
            y_shape = (len(indices), 2, 72, 14)
            x_out = np.lib.format.open_memmap(args.output / f"{split}_x.npy", mode="w+", dtype=np.float32, shape=x_shape)
            y_out = np.lib.format.open_memmap(args.output / f"{split}_y.npy", mode="w+", dtype=np.float32, shape=y_shape)
            snr_out = np.lib.format.open_memmap(args.output / f"{split}_snr_db.npy", mode="w+", dtype=np.float32, shape=(len(indices),))
            for start in range(0, len(indices), args.batch_size):
                end = min(start + args.batch_size, len(indices))
                batch_indices = indices[start:end]
                # MATLAB HDF5 reverses the in-memory axes and keeps samples last.
                x_out[start:end] = np.transpose(take_samples(x_src, batch_indices), (3, 2, 1, 0))
                y_out[start:end] = np.transpose(take_samples(y_src, batch_indices), (3, 2, 1, 0))
                snr_out[start:end] = take_samples(snr_src, batch_indices).reshape(-1)
            x_out.flush(); y_out.flush(); snr_out.flush()
            split_info[split] = {"samples": len(indices), "x_shape": x_shape, "y_shape": y_shape}
            print(f"Converted {split}: {len(indices)} samples")

        manifest = {
            "source": "MATLAB RIS-OFDM v7.3 import",
            "mat_file": args.mat_file.name,
            "mat_file_sha256": sha256(args.mat_file),
            "dataset_format": {"x": "[sample,real_imag,pilot_frequency,pilot_time]", "y": "[sample,real_imag,subcarrier,symbol]", "snr_db": "[sample]"},
            "pilot_configuration": {
                "count": int(len(pf) * len(pt)),
                "frequency_indices": (pf - 1).tolist(),
                "time_indices": (pt - 1).tolist(),
            },
            "split": {name: details["samples"] for name, details in split_info.items()},
            "shapes": {name: {"x": details["x_shape"], "y": details["y_shape"]} for name, details in split_info.items()},
            "snr_db_values": np.unique(np.asarray(snr_src).reshape(-1)).astype(float).tolist(),
            "normalization": "global_scale applied by MATLAB generator",
        }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Dataset ready: {args.output.resolve()}")


if __name__ == "__main__":
    main()
