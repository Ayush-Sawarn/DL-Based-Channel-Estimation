# Baseline implementations

This file records provenance and adaptations for the additional OFDM channel-estimation baselines. ReEsNet, ChannelNet, and Channelformer have PyTorch implementations. ChannelNet's full 24/48-pilot runs are complete; Channelformer is implemented and awaits user-run training.

## ReEsNet

### Sources inspected

| Source | Role | Checked-out revision | License file |
| --- | --- | --- | --- |
| [Li et al., “Deep Residual Learning Meets OFDM Channel Estimation”](https://doi.org/10.1109/LWC.2019.2962796) | Original method | N/A | N/A |
| [graceBaoXP/Residual_CNN](https://github.com/graceBaoXP/Residual_CNN) | Unofficial MATLAB reproduction; `Residual_transposed.m` and training script inspected | `90204f3c6cb3afa0f10022b27fea8998f1b05571` | No license file found in checkout |
| [SAIC-MONTREAL/CeBed](https://github.com/SAIC-MONTREAL/CeBed) | Benchmark implementation and SISO ReEsNet hyperparameters inspected | `d1a5e431801b74d95c16f424cb949eff36f64a12` | No license file found in checkout |
| [dianixn/Interpolation-ResNet](https://github.com/dianixn/Interpolation-ResNet) | Checked to distinguish the later interpolation-based model from ReEsNet | `b02366aafd69b84bb0bcceed8aa4970520d5b253` | GPL-2.0 (`LICENSE`) |
| [Mehran-Soltani/ChannelNet](https://github.com/Mehran-Soltani/ChannelNet) | ChannelNet SRCNN/DnCNN reference (`models.py`, `ChannelNet_train.py`) | `739a5bdd47ca400be12b6ad838743b6c01819cce` | No license file found in checkout |

The unofficial `Residual_CNN` README says the paper authors did not release their code and that the repository is an uncertain reproduction. It is useful as an architecture clue, not as proof of exact author code. Its ReEsNet graph shows a 16-filter 3x3 stem; four residual blocks, each with two 3x3 convolutions and a ReLU between them; a post-block 3x3 convolution; a global skip from the stem features; transposed-convolution upsampling; and a final 3x3 convolution to two real-valued output channels.

CeBed independently labels its model as an implementation of ReEsNet and specifies a SISO setup with 16 feature channels, four residual blocks, 3x3 convolutions, and an 11x11 transposed-convolution kernel. Its residual block is `Conv(3x3, ReLU) -> Conv(3x3) -> identity addition`. CeBed's ReEsNet layer graph agrees with the residual and global-skip structure above. The paper names transposed convolution but does not provide all of its kernel and padding details; the 11x11 kernel is therefore a reference implementation choice, not a paper-specified fact.

The `Interpolation-ResNet` repository explicitly describes a later lower-complexity interpolation network compared with ReEsNet. That model replaces transposed convolution with resizing, so it is not used for this baseline.

### PyTorch implementation and adaptations

Implementation: [`attrnet_ofdm/baselines/reesnet.py`](attrnet_ofdm/baselines/reesnet.py).

- Input is the existing compact noisy LS tensor `[B, 2, Pf, Pt]`; no full-grid zero filling, interpolation preprocessing, target data, or SNR labels are supplied to the network.
- The stem has 16 features. Four residual blocks each use two 3x3 convolutions with ReLU between them, followed by a 3x3 feature convolution and the original long skip addition.
- The two-channel output is produced by transposed convolution followed by a 3x3 convolution.
- Pilot layouts in this project have four time positions, which do not evenly divide the 14 output symbols. Frequency strides are 12 for 24 pilots (`6` to `72`) and 6 for 48 pilots (`12` to `72`). The adapted time stride is 4; output padding makes the produced time dimension exactly 14. Final strides are `(12,4)` and `(6,4)` respectively.
- The reference CeBed implementation uses TensorFlow `Conv2DTranspose(kernel_size=11, strides=scale, padding="same")`. PyTorch does not provide the same `same` convention for transposed convolution, so this port uses kernel 11, padding 5, and the smallest legal output padding producing exactly `[72,14]`: `(11,1)` for 24 pilots and `(5,1)` for 48 pilots. This preserves the transposed-convolution reconstruction mechanism but is not claimed to be bit-for-bit framework equivalence.
- The compact frequency rows are evenly selected with rounded indices by the existing MATLAB data-generation workflow; adjacent rows are treated as equally spaced in the compact image, as in the rectangular pilot-image reference model. This is an input-layout constraint of ReEsNet, recorded as a limitation.
- The model is trained from random initialization. There are no imported pretrained weights.

Trainable parameters are computed from the instantiated PyTorch model and saved with each run. The current 16-feature, four-block implementation has 52,466 trainable parameters for both the 24- and 48-pilot configurations. Do not assume the original paper and a framework adaptation have the same parameter count.

## Common experiment settings

The baseline scripts consume the existing `SavedOFDMDataset` splits. The current datasets are under `data/matlab_epa7_24pilots/` and `data/matlab_epa7_48pilots/`. The training loss sums squared real and imaginary errors per resource element before averaging. Validation selects the checkpoint using an equal-weight mean of the five per-SNR MSE values; test data are used only after selection. Evaluation reports per-SNR complex MSE and mean per-sample linear NMSE, plus aggregate metrics.

Initial settings follow the project protocol: seed 2025, Adam, learning rate `1e-3`, batch size 128, and 100 epochs. Full training is a separate user-run action; `train_baseline.py` has optional batch limits intended only for short sanity runs.

## ChannelNet

### Source architecture and implementation notes

The [ChannelNet paper](https://arxiv.org/abs/1810.05893) describes a two-stage image-estimation pipeline: interpolate the noisy LS pilot samples to a full-resolution image, use SRCNN for super-resolution, then freeze SRCNN and train DnCNN as the image-restoration stage. The channel's real and imaginary components are represented as separate one-channel images. The public reference code uses Gaussian RBF interpolation, SRCNN layers with 64 9x9 filters, 32 1x1 filters, and one 5x5 output filter, followed by the 20-convolution DnCNN noise-residual network.

The checked-out reference source is not directly executable as-is: `models.py` has a malformed interpolation function definition and legacy Keras layer/optimizer arguments, and the training entry point contains undefined variables and incomplete stage-two wiring. The PyTorch port follows the paper and layer definitions, rather than claiming to run the unmodified legacy script.

### PyTorch implementation and adaptations

Implementation: [`attrnet_ofdm/baselines/channelnet.py`](attrnet_ofdm/baselines/channelnet.py); shared two-stage trainer: [`train_baseline.py`](train_baseline.py).

- The model receives the same compact LS observations as ReEsNet, plus the known pilot coordinates from the dataset manifest. It does not receive target values or SNR labels.
- The original coordinate-specific pilot grids are replaced with the actual 24- and 48-pilot grids used in this project. A Gaussian RBF independently interpolates real and imaginary pilot images to `[72,14]`.
- RBF interpolation is linear in observed pilot values. The implementation computes its fixed interpolation matrix once from basis responses, yielding the same Gaussian-RBF mapping without refitting thousands of RBF systems during training.
- SRCNN is trained first to estimate the clean channel image. The selected SRCNN checkpoint is then frozen; DnCNN is trained on its reconstructed outputs to remove residual noise. Inference runs both stages in sequence.
- Real and imaginary images share the same SRCNN/DnCNN weights but are processed as separate one-channel inputs, then recombined to `[B,2,72,14]`.
- The paper trains separate networks for selected SNR operating points. For this matched comparison, ChannelNet is trained on the project's mixed 0, 5, 10, 15, and 20 dB train split. This is a stated adaptation; the same fixed SNR labels and test conditions are used for model comparison.
- The default `--epochs 100` applies to each stage. The reference training code uses different epoch counts for SRCNN and DnCNN; validation curves should guide any extension or tuning.

The adapted ChannelNet has 676,354 trainable parameters. Both 24- and 48-pilot full runs and test evaluations are saved under `runs/baselines/channelnet_{24,48}_seed2025/`; comparison files are regenerated by `compare_baselines.py`.

Example commands, in order:

```powershell
python train_baseline.py --model channelnet --pilots 24 --data-dir data/matlab_epa7_24pilots --epochs 100 --batch-size 128 --learning-rate 0.001 --seed 2025 --device auto --output runs/baselines/channelnet_24_seed2025
python train_baseline.py --model channelnet --pilots 48 --data-dir data/matlab_epa7_48pilots --epochs 100 --batch-size 128 --learning-rate 0.001 --seed 2025 --device auto --output runs/baselines/channelnet_48_seed2025
```

For ChannelNet, `--batch-size 128` means 128 grayscale component images per optimizer batch (the data loader therefore batches 64 complex channel examples). Each run trains SRCNN for the requested epochs, freezes it, trains DnCNN for the same number of epochs, then evaluates the selected full pipeline on the held-out test split.

## Channelformer

### Source architecture

Sources: [Channelformer paper](https://arxiv.org/abs/2302.04368) and the [official MATLAB repository](https://github.com/dianixn/Channelformer). The repository identifies the `+transformer` package, `+HA03/Encoder_block.m`, `+HA03/Decoder_block.m`, `Training_hybrid_offline.m`, and `Readme.txt` as the offline Channelformer implementation. Its license is GPL-2.0. A local clone was attempted but the shell could not connect to GitHub; the official source files and README were inspected through GitHub.

The port in [`attrnet_ofdm/baselines/channelformer.py`](attrnet_ofdm/baselines/channelformer.py) preserves the offline architecture:

- Flatten compact LS pilots in time-column order, keeping real and imaginary values as the two input features.
- Project the pilot sequence to Q, K, and V, split it into attention heads, apply scaled attention, and use a residual connection with sequence normalization.
- Apply the convolutional pre-network: 2x2 convolution to five encoder features, GELU, 2x2 convolution back to one feature, then residual normalization.
- Decode with a 5x5 convolution to 12 features, three residual blocks with two 5x5 convolutions and ReLU, and residual normalization.
- Expand the pilot sequence to 1,008 resource elements with the paper's shared fully connected resizer, then project to one output feature and reshape to `[B,2,72,14]`.

### Project adaptations

- The attention head count is the number of pilot-time positions (four in both current datasets). Thus the 24-pilot input is split into four groups of six frequency pilots, and 48 pilots into four groups of twelve. The layer widths, three residual blocks, and kernel size follow the offline Channelformer design.
- The paper's offline model uses complete noise-free channel targets and predicts the full slot, so it matches this repository's supervised dataset protocol. The online model is not used.
- The paper trains on ETU with a different SNR/Doppler range and uses Huber loss. For a matched baseline comparison, this port trains on the existing EPA7 splits and uses the common real-plus-imaginary MSE objective required by `Baseline.md`. These are documented experimental adaptations, not paper-identical settings.
- Training uses the common script's Adam optimizer, seed 2025, and 100 epochs by default. Parameter counts are recorded from the instantiated model.

Commands, to run one pilot budget at a time:

```powershell
python train_baseline.py --model channelformer --pilots 24 --data-dir data/matlab_epa7_24pilots --epochs 100 --batch-size 128 --learning-rate 0.001 --seed 2025 --device auto --output runs/baselines/channelformer_24_seed2025
python train_baseline.py --model channelformer --pilots 48 --data-dir data/matlab_epa7_48pilots --epochs 100 --batch-size 128 --learning-rate 0.001 --seed 2025 --device auto --output runs/baselines/channelformer_48_seed2025
```

Each run saves the best validation-MSE checkpoint, configuration, training log, model summary, and per-SNR test metrics. Once both runs finish, `python compare_baselines.py --pilots 24 48` regenerates the combined MSE tables and plots.

## Reference checkout notes

The other inspected checkouts are in `external_baselines/` and are excluded from Git. Do not commit nested Git histories, datasets, or trained artifacts. Channelformer source was reviewed online because the shell could not access GitHub.
