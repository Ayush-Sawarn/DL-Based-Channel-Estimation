
"""Classical pilot interpolation and LMMSE baselines.

Baselines:
1. LS + Linear Interpolation
2. Train-only Separable Genie LMMSE
3. Train-only Full Genie LMMSE with shrinkage
4. Per-symbol frequency-domain PDP-LMMSE, followed by time interpolation
   only when pilot-bearing OFDM symbols are missing.

Channel shape: (72 subcarriers, 14 OFDM symbols)
Flattening convention: C-order (frequency, time).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import griddata
from scipy.linalg import solve

from attrnet_ofdm.data import SavedOFDMDataset


# ============================================================
# 1. CONFIGURATION AND DATA UTILITIES
# ============================================================

NF = 72
NT = 14


def manifest_coords(data: SavedOFDMDataset) -> np.ndarray:
    """Read pilot coordinates from dataset manifest."""

    pc = data.manifest["pilot_configuration"]

    if "frequency_indices" in pc:
        rows = np.asarray(pc["frequency_indices"], dtype=int)
        cols = np.asarray(pc["time_indices"], dtype=int)
    else:
        rows = (
            np.asarray(
                pc["frequency_indices_matlab_one_based"],
                dtype=int
            ) - 1
        )
        cols = (
            np.asarray(
                pc["time_indices_matlab_one_based"],
                dtype=int
            ) - 1
        )

    return np.asarray(
        [(f, t) for f in rows for t in cols],
        dtype=np.int64
    )


def complex_grid(ri: np.ndarray) -> np.ndarray:
    """Convert real-imaginary representation to complex."""

    return ri[..., 0, :, :] + 1j * ri[..., 1, :, :]


def complex_observations(ri: np.ndarray) -> np.ndarray:
    """Convert pilot observations to (samples, pilots) complex array."""

    ri = np.asarray(ri)

    return (
        ri.transpose(0, 2, 3, 1)
        .reshape(len(ri), -1, 2)
        .astype(np.float64, copy=False)
    )[..., 0] + 1j * (
        ri.transpose(0, 2, 3, 1)
        .reshape(len(ri), -1, 2)
        .astype(np.float64, copy=False)
    )[..., 1]


# ============================================================
# 2. SEPARABLE GENIE COVARIANCE
# ============================================================

def separable_covariance(train_y: np.ndarray) -> np.ndarray:
    """
    Estimate separable 2D covariance from clean training channels.

    R = Rf kron Rt

    Uses training channels only.
    """

    channels = complex_grid(
        np.asarray(train_y)
    ).astype(np.complex128, copy=False)

    # Frequency covariance
    rf = np.einsum(
        "sft,sgt->fg",
        channels,
        channels.conj(),
        optimize=True
    ) / (len(channels) * NT)

    # Time covariance
    rt = np.einsum(
        "sft,sfu->tu",
        channels,
        channels.conj(),
        optimize=True
    ) / len(channels)

    # Normalize frequency covariance to unit trace.
    rf /= max(np.trace(rf).real, 1e-12)

    # C-order flattening: frequency-major, time-minor.
    return np.kron(rf, rt)


# ============================================================
# 3. FULL GENIE COVARIANCE WITH SHRINKAGE
# ============================================================

def full_covariance(
    train_y: np.ndarray,
    separable: np.ndarray,
    shrinkage: float = 0.1
) -> np.ndarray:
    """
    Estimate full empirical channel covariance.

    R_full = (1-alpha)*R_empirical + alpha*R_separable
    """

    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("Shrinkage must be between 0 and 1.")

    flat = (
        complex_grid(np.asarray(train_y))
        .reshape(len(train_y), -1)
        .astype(np.complex128, copy=False)
    )

    cov = flat.T @ flat.conj() / len(flat)

    cov = (
        (1.0 - shrinkage) * cov
        + shrinkage * separable
    )

    return (cov + cov.conj().T) / 2


# ============================================================
# 4. PDP-BASED FREQUENCY-DOMAIN LMMSE
# ============================================================

def exponential_pdp_covariance(
    nf: int = NF,
    delay_taps: int = 5,
    decay: float = 1.0,
    channel_power: float = 1.0
) -> np.ndarray:
    """Frequency covariance implied by an exponential power-delay profile.

    H[k] = sum_l h[l] exp(-j 2 pi k l / nf)
    E[|h[l]|^2] = PDP[l]

    Therefore Rf[k,m] = E[H[k] H[m]^*]
                       = sum_l PDP[l] exp(-j 2 pi (k-m)l/nf).

    `decay` is a model parameter, not a value specified numerically by
    Shen et al. Set `channel_power` to the average channel power per
    subcarrier represented by this covariance (normally estimate/verify
    this from the channel-generation model).
    """
    if not 1 <= delay_taps <= nf:
        raise ValueError("delay_taps must be between 1 and nf")
    if decay <= 0:
        raise ValueError("decay must be positive")
    if channel_power <= 0:
        raise ValueError("channel_power must be positive")

    delays = np.arange(delay_taps, dtype=np.float64)
    pdp = np.exp(-delays / decay)
    pdp = channel_power * pdp / pdp.sum()

    k = np.arange(nf)
    delta = k[:, None] - k[None, :]
    phase = np.exp(
        -1j * 2.0 * np.pi * delta[:, :, None]
        * delays[None, None, :] / nf
    )
    rf = np.sum(phase * pdp[None, None, :], axis=-1)

    # Numerical Hermitian symmetrization.
    return ((rf + rf.conj().T) / 2).astype(np.complex128)


def pdp_frequency_lmmse_one(
    values: np.ndarray,
    coords: np.ndarray,
    rf: np.ndarray,
    sigma2: float,
    nt: int = NT
) -> np.ndarray:
    """Estimate all subcarriers separately at each pilot-bearing OFDM symbol.

    This follows the paper's frequency-domain LMMSE structure. It does not
    invent a temporal covariance. The output is (NF, number_of_pilot_times).
    `values` must follow the same order as `coords`.
    """
    if sigma2 < 0:
        raise ValueError("Noise variance cannot be negative")
    if rf.shape != (NF, NF):
        raise ValueError(f"Expected frequency covariance {(NF, NF)}, got {rf.shape}")
    if len(values) != len(coords):
        raise ValueError("Pilot values and coordinates have different lengths")

    pilot_times = np.unique(coords[:, 1])
    estimates = np.empty((NF, len(pilot_times)), dtype=np.complex128)

    for j, t in enumerate(pilot_times):
        mask = coords[:, 1] == t
        pilot_freqs = coords[mask, 0]
        y_p = np.asarray(values[mask], dtype=np.complex128)

        # R_{H,H_p} and R_{H_p,H_p} for this OFDM symbol.
        cross = rf[:, pilot_freqs]
        pp = rf[np.ix_(pilot_freqs, pilot_freqs)]
        pp = pp + sigma2 * np.eye(len(pilot_freqs), dtype=np.complex128)

        # W = R_{H,H_p} (R_{H_p,H_p} + sigma2 I)^(-1)
        # Solve rather than explicitly forming the inverse.
        weights = solve(
            pp,
            cross.conj().T,
            assume_a="her",
            check_finite=False
        ).conj().T
        estimates[:, j] = weights @ y_p

    return estimates


def pdp_frequency_lmmse_time_interpolated(
    values: np.ndarray,
    coords: np.ndarray,
    rf: np.ndarray,
    sigma2: float,
    nf: int = NF,
    nt: int = NT
) -> np.ndarray:
    """Full-grid estimate: frequency LMMSE at pilot times, then time interpolation.

    If every OFDM symbol has pilots, this is just per-symbol frequency
    LMMSE. If only selected symbols have pilots, linear interpolation is
    used across time. This temporal interpolation is an explicit practical
    extension; it is NOT claimed to be the paper's temporal LMMSE model.
    """
    pilot_times = np.unique(coords[:, 1])
    estimates = pdp_frequency_lmmse_one(
        values=values,
        coords=coords,
        rf=rf,
        sigma2=sigma2,
        nt=nt
    )

    if len(pilot_times) == nt and np.array_equal(pilot_times, np.arange(nt)):
        return estimates.reshape(nf, nt)

    # np.interp handles the real and imaginary parts separately and holds
    # the nearest estimate outside the observed pilot-time interval.
    full = np.empty((nf, nt), dtype=np.complex128)
    target_times = np.arange(nt)
    for f in range(nf):
        full[f, :] = (
            np.interp(target_times, pilot_times, estimates[f, :].real)
            + 1j * np.interp(target_times, pilot_times, estimates[f, :].imag)
        )
    return full


# ============================================================
# 5. GENERIC LMMSE FILTER
# ============================================================

def lmmse_filter(
    cov: np.ndarray,
    coords: np.ndarray,
    sigma2: float
) -> np.ndarray:
    """
    Construct LMMSE filter.

    H_hat = R_HHp @ inv(R_HpHp + sigma2*I) @ y_p
    """

    if sigma2 < 0:
        raise ValueError("Noise variance cannot be negative.")

    pilot_idx = coords[:, 0] * NT + coords[:, 1]

    cross = cov[:, pilot_idx]

    pp = (
        cov[np.ix_(pilot_idx, pilot_idx)]
        + sigma2 * np.eye(len(pilot_idx))
    )

    filt = solve(
        pp,
        cross.conj().T,
        assume_a="her",
        check_finite=False
    ).conj().T

    return filt


def lmmse_one(
    cov: np.ndarray,
    coords: np.ndarray,
    values: np.ndarray,
    sigma2: float
) -> np.ndarray:
    """Apply LMMSE filter to one channel realization."""

    filt = lmmse_filter(cov, coords, sigma2)

    return (filt @ values).reshape(NF, NT)


# ============================================================
# 6. INTERPOLATION BASELINE
# ============================================================

def interp_one(
    values: np.ndarray,
    coords: np.ndarray
) -> np.ndarray:
    """Linear interpolation over frequency-time pilot positions."""

    rows = np.unique(coords[:, 0])
    cols = np.unique(coords[:, 1])

    # General scattered pilot arrangement.
    if len(rows) * len(cols) != len(coords):

        fq, tq = np.meshgrid(
            np.arange(NF),
            np.arange(NT),
            indexing="ij"
        )

        points = np.stack(
            (fq.ravel(), tq.ravel()),
            axis=-1
        )

        out = griddata(
            coords,
            values,
            points,
            method="linear"
        )

        missing = ~np.isfinite(out)

        if np.any(missing):
            out[missing] = griddata(
                coords,
                values,
                points[missing],
                method="nearest"
            )

        return out.reshape(NF, NT)

    # Cartesian pilot arrangement.
    grid = values.reshape(len(rows), len(cols))

    fq, tq = np.meshgrid(
        np.arange(NF),
        np.arange(NT),
        indexing="ij"
    )

    if len(rows) < 2 or len(cols) < 2:
        raise ValueError(
            "Linear interpolation requires at least "
            "two distinct pilot frequencies and times."
        )

    fi = np.clip(
        np.searchsorted(rows, fq) - 1,
        0,
        len(rows) - 2
    )

    ti = np.clip(
        np.searchsorted(cols, tq) - 1,
        0,
        len(cols) - 2
    )

    f0, f1 = rows[fi], rows[fi + 1]
    t0, t1 = cols[ti], cols[ti + 1]

    af = (
        (fq - f0) / np.maximum(f1 - f0, 1)
    ).astype(np.float64)

    at = (
        (tq - t0) / np.maximum(t1 - t0, 1)
    ).astype(np.float64)

    out = (
        (1 - af) * (1 - at) * grid[fi, ti]
        + af * (1 - at) * grid[fi + 1, ti]
        + (1 - af) * at * grid[fi, ti + 1]
        + af * at * grid[fi + 1, ti + 1]
    )

    return out


# ============================================================
# 7. METRICS
# ============================================================

def score(
    pred: np.ndarray,
    target: np.ndarray
) -> tuple[float, float]:

    error = np.abs(pred - target) ** 2

    power = np.abs(target) ** 2

    mse = error.mean()

    nmse = error.sum() / max(power.sum(), 1e-12)

    return float(mse), float(nmse)


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Classical OFDM channel estimation baselines."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/classical_baselines.csv")
    )

    parser.add_argument(
        "--shrinkage",
        type=float,
        default=0.1
    )

    # PDP parameters.
    parser.add_argument(
        "--pdp-taps",
        type=int,
        default=5
    )

    parser.add_argument(
        "--pdp-decay",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--pdp-power",
        type=float,
        default=1.0
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train = SavedOFDMDataset(
        args.data_dir,
        "train"
    )

    test = SavedOFDMDataset(
        args.data_dir,
        "test"
    )

    coords = manifest_coords(train)

    if np.any(coords[:, 0] < 0) or np.any(coords[:, 0] >= NF):
        raise ValueError("Pilot frequency coordinate outside [0, NF-1]")
    if np.any(coords[:, 1] < 0) or np.any(coords[:, 1] >= NT):
        raise ValueError("Pilot time coordinate outside [0, NT-1]")
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Duplicate pilot coordinates found in manifest")

    print("\n========== DATASET ==========")

    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Number of pilots:", len(coords))

    # --------------------------------------------------------
    # Estimate train-only covariance matrices
    # --------------------------------------------------------

    print("\n========== COVARIANCE ESTIMATION ==========")

    print("Estimating separable covariance...")

    cov_sep = separable_covariance(train.y)

    print("Estimating full covariance...")

    cov_full = full_covariance(
        train.y,
        cov_sep,
        args.shrinkage
    )

    print("Constructing analytical frequency PDP covariance...")

    cov_pdp_f = exponential_pdp_covariance(
        nf=NF,
        delay_taps=args.pdp_taps,
        decay=args.pdp_decay,
        channel_power=args.pdp_power
    )

    print("Separable covariance:", cov_sep.shape)
    print("Full covariance:", cov_full.shape)
    print("PDP frequency covariance:", cov_pdp_f.shape)
    print("Pilot-bearing OFDM symbols:", np.unique(coords[:, 1]).tolist())

    # --------------------------------------------------------
    # Estimate LS observation noise variance from training
    # --------------------------------------------------------

    print("\n========== NOISE ESTIMATION ==========")

    train_ls = complex_observations(train.x)

    train_true_grid = complex_grid(
        np.asarray(train.y)
    )

    train_true = train_true_grid[
        :,
        coords[:, 0],
        coords[:, 1]
    ]

    if train_ls.shape != train_true.shape:
        raise ValueError(
            f"LS and ground truth shapes do not match: "
            f"{train_ls.shape} vs {train_true.shape}. "
            "Check the shape and ordering of dataset x."
        )

    noise_by_snr = {}

    for snr in np.unique(train.snr_db):

        mask = train.snr_db == snr

        diff = train_ls[mask] - train_true[mask]

        # E[|n_p|^2] for complex LS observation noise.
        noise_by_snr[float(snr)] = float(
            np.mean(np.abs(diff) ** 2)
        )

    print("Noise variance by SNR:")

    for snr, variance in noise_by_snr.items():
        print(f"SNR {snr:6.1f} dB : {variance:.8e}")

    # --------------------------------------------------------
    # Test evaluation
    # --------------------------------------------------------

    print("\n========== TEST EVALUATION ==========")

    rows = []

    model_names = [
        "LS+linear_interp",
        "genie_separable_LMMSE",
        "genie_full_LMMSE",
        "PDP_freq_LMMSE+time_interp"
    ]

    for snr in np.unique(test.snr_db):

        print(f"\nEvaluating SNR = {snr} dB")

        ix = np.flatnonzero(
            test.snr_db == snr
        )

        sigma2 = noise_by_snr[float(snr)]

        # Construct filters once per SNR.
        filt_sep = lmmse_filter(
            cov_sep,
            coords,
            sigma2
        )

        filt_full = lmmse_filter(
            cov_full,
            coords,
            sigma2
        )


        predictions = {
            name: [] for name in model_names
        }

        # ----------------------------------------------------
        # Predict each test realization
        # ----------------------------------------------------

        for i in ix:

            ls = complex_observations(
                np.asarray(test.x[i:i + 1])
            )[0]

            # LS + interpolation
            pred_interp = interp_one(
                ls,
                coords
            )

            # Separable genie LMMSE
            pred_sep = (
                filt_sep @ ls
            ).reshape(NF, NT)

            # Full genie LMMSE
            pred_full = (
                filt_full @ ls
            ).reshape(NF, NT)

            # Per-symbol frequency PDP-LMMSE, with time interpolation
            # only if the dataset has pilot-free OFDM symbols.
            pred_pdp = pdp_frequency_lmmse_time_interpolated(
                values=ls,
                coords=coords,
                rf=cov_pdp_f,
                sigma2=sigma2,
                nf=NF,
                nt=NT
            )

            predictions["LS+linear_interp"].append(
                pred_interp
            )

            predictions["genie_separable_LMMSE"].append(
                pred_sep
            )

            predictions["genie_full_LMMSE"].append(
                pred_full
            )

            predictions["PDP_freq_LMMSE+time_interp"].append(
                pred_pdp
            )

        # ----------------------------------------------------
        # Calculate metrics
        # ----------------------------------------------------

        target = complex_grid(
            np.asarray(test.y[ix])
        )

        for name, pred in predictions.items():

            pred = np.asarray(pred)

            mse, nmse = score(
                pred,
                target
            )

            row = {
                "model": name,
                "snr_db": float(snr),
                "mse": mse,
                "nmse": nmse,
                "nmse_db": float(
                    10 * np.log10(max(nmse, 1e-30))
                ),
                "samples": len(ix),
                "shrinkage": (
                    args.shrinkage
                    if name == "genie_full_LMMSE"
                    else ""
                ),
                "pdp_taps": (
                    args.pdp_taps
                    if name == "PDP_freq_LMMSE+time_interp"
                    else ""
                ),
                "pdp_decay": (
                    args.pdp_decay
                    if name == "PDP_freq_LMMSE+time_interp"
                    else ""
                ),
                "pdp_power": (
                    args.pdp_power
                    if name == "PDP_freq_LMMSE+time_interp"
                    else ""
                ),
                "noise_variance": sigma2,
                "noise_variance_source": (
                    "training LS residuals at matching SNR; assumes unit-power-normalized LS observations"
                )
            }

            rows.append(row)

            print(
                f"{name:28s} "
                f"MSE={mse:.8e} "
                f"NMSE={nmse:.8e} "
                f"NMSE(dB)={row['nmse_db']:.3f}"
            )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with args.output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n========== COMPLETE ==========")

    print("Results saved to:", args.output)

    print("Baselines:", model_names)

    print("Shrinkage:", args.shrinkage)

    print("PDP taps:", args.pdp_taps)

    print("PDP decay:", args.pdp_decay)

    print("PDP power:", args.pdp_power)

    print("Noise variances:", noise_by_snr)


if __name__ == "__main__":
    main()
