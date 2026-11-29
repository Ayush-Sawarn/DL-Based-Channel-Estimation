# PACE-Net: Complete Model Walkthrough

PACE-Net (Pilot-Attention Coefficient Estimator) reconstructs the complete complex OFDM channel from noisy least-squares (LS) observations at known pilot positions. The implementation is in [`attrnet_ofdm/pacenet.py`](attrnet_ofdm/pacenet.py); training and evaluation entry points are [`train_pacenet.py`](train_pacenet.py) and [`evaluate_pacenet.py`](evaluate_pacenet.py).

PACE-Net estimates a channel from the supplied pilot pattern. It does **not** choose or move pilot locations.

## Architecture image

The reference diagram below shows the 24-pilot configuration and its two estimation branches.

![PACE-Net architecture diagram](results/figures/PACE_Net_reference-1.png)

The image labels the grid-attention weights as `[B, 1008, 24]`. In the code, the attention weights retain the four-head axis, so the tensor is `[B, 4, 1008, N]` (`N=24` for this image). Each head's output is combined using learned complex gains. The diagram's "masked mean pooling" is ordinary mean pooling for the project's fixed-size batches, which do not use a padding mask.

## End-to-end flowchart

```mermaid
flowchart TD
    A[Compact noisy LS pilot grid<br/>B x 2 x Pf x Pt] --> B[Flatten to N pilot values<br/>real and imaginary]
    C[Pilot coordinates<br/>subcarrier and OFDM symbol] --> D[Normalize and make Fourier features<br/>26 coordinate features per pilot]
    B --> E[Concatenate LS value and position<br/>28 features per pilot]
    D --> E
    E --> F[Tokenizer MLP<br/>28 to 16 to 16]
    F --> G[Two pilot self-attention encoder blocks<br/>4 heads, width 16]
    G --> Z[Encoded pilot tokens Z<br/>B x N x 16]
    Z --> P[Mean pool and LayerNorm<br/>global context z_mean: B x 16]

    Z --> L[18 learned latent queries<br/>cross-attend to Z]
    L --> C1[Coefficient head<br/>18 complex coefficients = 6 x 3]
    C1 --> B1[Learned delay and Doppler basis expansion]
    B1 --> HB[H_basis<br/>complex B x 72 x 14]

    GC[All 72 x 14 grid coordinates] --> GE[Fourier features and grid embedding]
    P --> CP[Project context and add to grid queries]
    GE --> CP
    CP --> GA[Four-head grid-to-pilot attention over Z]
    Z --> GA
    GA --> W[Per-head weights<br/>B x 4 x 1008 x N]
    B --> LI[Original complex LS pilot values]
    W --> LI
    LI --> HL[Learned complex head combination]
    HL --> HLIN[H_lin<br/>complex B x 72 x 14]

    P --> GATE[Context-conditioned sigmoid gate]
    HB --> GATE
    HLIN --> GATE
    GATE --> H0[Fused estimate H0]
    H0 --> R[Concatenate H0, H_basis, H_lin<br/>6 real-valued channels]
    HB --> R
    HLIN --> R
    R --> REFINE[Conv 6 to 16, GELU, Conv 16 to 2<br/>residual refinement]
    H0 --> ADD[Residual addition]
    REFINE --> ADD
    ADD --> OUT[Full channel estimate<br/>B x 2 x 72 x 14, real and imaginary]
```

Here `B` is the number of samples in a batch, `N` is the number of pilots, `Pf` and `Pt` are the compact pilot-grid dimensions, and `1008 = 72 x 14` output resource elements. The model supports the project's 12-, 16-, 24-, and 48-pilot datasets; the 24-pilot diagram uses `N=24` as an example.

## Input and coordinate features

The saved dataset input is `[B, 2, Pf, Pt]`: channel axis 0 stores the real LS values and channel axis 1 stores the imaginary LS values. For 24 pilots, `Pf=6` and `Pt=4`, so there are `N=24` pilot observations. For 48 pilots, `Pf=12`, `Pt=4`, and `N=48`.

Each pilot is paired with a zero-based coordinate `(f,t)`, where `f` is its subcarrier index from 0 to 71 and `t` is its OFDM-symbol index from 0 to 13. For the 24-pilot MATLAB dataset, the six frequency indices are `[0, 14, 28, 43, 57, 71]` and the four time indices are `[0, 4, 9, 13]`; their Cartesian product gives the 24 pilot positions. These are evenly spaced grid locations, not random samples from a uniform probability distribution.

The code normalizes the coordinates as:

```text
f_norm = f / 71
t_norm = t / 13
```

For each normalized coordinate value `u`, it appends `u` and sine/cosine features at six scales `2^i * pi`, for `i=0,...,5`. That gives 13 features per coordinate and 26 per pilot. The features are coordinate descriptors; they are not a Fourier transform of the LS observation or the channel.

For each pilot, PACE-Net concatenates its 26 coordinate features with the two LS components `[real, imag]`, making a 28-value input vector. The resulting batch has shape `[B, N, 28]`.

## Layer-by-layer operation

### 1. Tokenizer MLP

The tokenizer maps each 28-value pilot vector to a 16-value token:

```text
Linear(28, 16) -> GELU -> Linear(16, 16)
```

The output shape is `[B, N, 16]`. Each token represents one pilot's observed complex value and location in a learned feature space. The same tokenizer is applied independently to every pilot.

### 2. Pilot self-attention encoder

PACE-Net applies two pre-LayerNorm encoder blocks. In each block:

1. LayerNorm normalizes the input tokens.
2. Four-head self-attention lets each pilot token gather information from all `N` pilot tokens.
3. The attention output is added to the input through a residual connection.
4. A feed-forward network maps `16 -> 32 -> 16`, with GELU and dropout between the linear layers, and adds its output through another residual connection.

With token width 16 and four heads, each head works with 4-dimensional query, key, and value vectors for each pilot. The self-attention weights have shape `[B, 4, N, N]`. They are learned from the pilot tokens; the model does not assign fixed meanings to individual heads. The output remains `[B, N, 16]`.

**Purpose:** let each pilot representation use the other observed pilots to interpret its own value. This builds cross-pilot relationships before either channel-estimation branch runs.

### 3. Global pilot context

The encoder output is averaged over the pilot dimension and passed through LayerNorm:

```text
Z: [B, N, 16] -> mean over N -> z_mean: [B, 16]
```

If a padding mask is supplied, padded tokens are excluded from the average. The fixed-size datasets in this project use no padding, so the operation is ordinary mean pooling.

**Purpose:** produce one compact summary per sample. PACE-Net uses it to condition the grid queries in Branch 2 and the gate that fuses the two branch estimates.

### 4. Branch 1 — latent coefficient decoder

The model has `L*K = 6*3 = 18` learned latent query vectors, each of width 16. They are expanded across the batch and cross-attend to the encoded pilot tokens `Z` using one latent block. The block contains four-head cross-attention and a `16 -> 32 -> 16` feed-forward network. Latent self-attention is disabled in the default configuration.

The result contains 18 pilot-informed latent vectors. The coefficient head maps each vector to two numbers, interpreted as the real and imaginary parts of a complex coefficient. They are arranged as six delay components by three Doppler components:

```text
18 vectors -> 18 complex coefficients -> C with shape [B, 6, 3]
```

**Purpose:** create a compact coefficient description of the channel that can be expanded over all frequency and time locations.

### 5. Branch 1 — delay-Doppler basis expansion

PACE-Net learns complex frequency and time bases, initialized from DFT-like phase patterns:

```text
Bf: [72, 6]    frequency basis
Bt: [14, 3]    time/Doppler basis
C:  [B, 6, 3]  predicted complex coefficients
```

For each sample, it combines every coefficient with one frequency-basis component and one time-basis component:

```text
H_basis[b,f,t] = sum over l,k of Bf[f,l] * C[b,l,k] * Bt[t,k]
```

This produces a complex estimate `H_basis` with shape `[B, 72, 14]`, then the code represents it as two real-valued channels for fusion.

**Purpose:** encode an explicit low-dimensional, frequency/time-structured way to construct the full channel, rather than predicting all 1008 complex positions independently.

### 6. Branch 2 — grid-query embedding and context

The output grid has `72*14 = 1008` coordinates. PACE-Net normalizes each grid coordinate, computes the same kind of Fourier coordinate features, and maps them to a 16-value grid embedding. It projects the pooled context through a `16 -> 16` linear layer and adds it to each grid embedding:

```text
grid query = grid embedding + projected z_mean
```

**Purpose:** make each output query depend both on its location and on the current sample's overall pilot context.

### 7. Branch 2 — attention-weighted LS interpolation

Each of the 1008 grid queries attends to the encoded pilot tokens using four heads. For each head and output coordinate, the model computes attention scores across the `N` pilot tokens and applies softmax over the pilot dimension. The attention-weight tensor therefore has shape:

```text
[B, 4, 1008, N]
```

The weights are applied to the **original complex LS pilot values**, not to learned value vectors. Each head produces a complex grid estimate; four learned complex head gains combine them into `H_lin`, with shape `[B, 72, 14]`.

**Purpose:** preserve a direct path from the measured pilot values to each estimated channel location while learning where each grid point should gather pilot information from.

### 8. Gated fusion

The global context is passed through a linear layer and sigmoid to produce one gate value per sample. The gate balances the two estimates:

```text
g = sigmoid(Linear(z_mean))
H0 = g * H_basis + (1 - g) * H_lin
```

`g` has broadcast shape `[B, 1, 1, 1]` when applied to the channel grid.

**Purpose:** let the model choose, for each sample, how much to rely on the basis reconstruction and how much to rely on the pilot-value interpolation branch.

### 9. Convolutional residual refinement

PACE-Net converts both branch estimates to real/imaginary channel form, concatenates them with the fused estimate, and obtains six input channels:

```text
[H0, H_basis, H_lin]: [B, 6, 72, 14]
Conv2D(6, 16, 3x3) -> GELU -> Conv2D(16, 2, 3x3)
H_final = H0 + refinement_residual
```

The final convolution is initialized to zero, so the refinement starts as a zero residual. The output is `[B, 2, 72, 14]`, with real and imaginary parts on channel axis 1.

**Purpose:** correct local errors left by the fused estimate while retaining the original estimate through a residual connection.

## Training, loss, and saved runs

The training script reads the same saved EPA splits as AttRNet and takes pilot coordinates from `manifest.json`. SNR labels are used for reporting, not as model inputs. The default `pace_s` configuration has width 16, four heads, two encoder blocks, one latent decoder block, `L=6`, `K=3`, both branches enabled, and residual refinement. It has 11,457 trainable parameters in this implementation.

The loss is the project complex-channel MSE:

```python
(prediction - target).square().sum(dim=1).mean()
```

This sums squared real and imaginary error per resource element, then averages across samples and the 72x14 output grid. Checkpoint selection uses the equal-weight mean of validation MSE across SNR groups; the held-out test split is evaluated after selection.

Example 24-pilot training command:

```powershell
python train_pacenet.py --pilots 24 --data-dir data/matlab_epa7_24pilots --epochs 100 --batch-size 128 --seed 2025 --preset pace_s
```

The corresponding run is stored in `runs/pacenet_24_pace_s_seed2025/`; the 48-pilot run is in `runs/pacenet_48_pace_s_seed2025/`. Each run stores a checkpoint, configuration, training log, and per-SNR test metrics. Current PACE-Net EPA7 accuracy comparisons are in [`results/pacenet_vs_attrnet_24pilots.csv`](results/pacenet_vs_attrnet_24pilots.csv) and [`results/pacenet_vs_attrnet_48pilots.csv`](results/pacenet_vs_attrnet_48pilots.csv). Separate PACE-Net robustness results on EPA2/EPA4/EPA7 are in [`results/pacenet_robustness_metrics.csv`](results/pacenet_robustness_metrics.csv).

Evaluate a saved test checkpoint with:

```powershell
python evaluate_pacenet.py --checkpoint runs/pacenet_24_pace_s_seed2025/best.pt --data-dir data/matlab_epa7_24pilots --split test
```

The architecture and presets follow the cloned implementation in `../PaceNet_reference/attrnet_ofdm/pacenet.py` and its [`PACENET_ARCHITECTURE.md`](../PaceNet_reference/PACENET_ARCHITECTURE.md). The image's 24-pilot dimensions are an example; in code, `N` changes with the pilot budget while the output remains `[B, 2, 72, 14]`.
