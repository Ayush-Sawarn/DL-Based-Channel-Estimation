# OFDM Channel Estimation: AttRNet and PACE-Net

This project reproduces AttRNet-FC and AttRNet-Conv from Gao et al., *Deep Residual Learning With Attention Mechanism for OFDM Channel Estimation*, implements PACE-Net, and evaluates additional channel-estimation baselines. Work so far covers MATLAB dataset generation, AttRNet replication, PACE-Net training and comparison, ReEsNet, ChannelNet and Channelformer baseline comparisons, EPA channel-robustness experiments, and the first IRS-assisted SISO workflow. Baseline comparisons are available for 24 and 48 pilots; this README highlights the 48-pilot baseline chart. See [`BASELINES.md`](BASELINES.md) for baseline sources, adaptations, and training details. The IRS dataset generation and model evaluation are the next steps.

## 1. Dataset generation

The main experiments use MATLAB-generated SISO OFDM data. Each example contains noisy LS channel observations at pilot positions and the corresponding full channel target:

```text
pilot input: [2, pilot-frequency positions, pilot-time positions]
target:      [2, 72 subcarriers, 14 OFDM symbols]
```

The two channels store real and imaginary parts. The generator uses LTE Toolbox's `lteFadingChannel`, the EPA 7-path profile, a 2.5 GHz carrier, 50 km/h receiver speed, 15 kHz subcarrier spacing, QPSK, and a 16-sample cyclic prefix. The derived sample rate is 1.08 MHz and the maximum Doppler is about 115.82 Hz.

Each pilot-count dataset contains 20,000 examples: 12,000 training, 4,000 validation, and 4,000 test samples. SNR values are 0, 5, 10, 15, and 20 dB, evenly allocated within each split. The project has data for 12, 16, 24, and 48 pilots. The 24- and 48-pilot counts are those reported in the AttRNet paper; 12 and 16 are additional reduced-overhead experiments.

Pilots use evenly spaced rectangular grids: four pilot-time positions and 3, 4, 6, or 12 pilot-frequency positions for 12, 16, 24, or 48 pilots. The paper does not specify pilot coordinates, SNR allocation, or random seeds, so these are recorded project choices rather than claims about the authors' unpublished setup.

Dataset-generation and import details are in [`DATA_GENERATION_README.md`](DATA_GENERATION_README.md) and [`matlab/README.md`](matlab/README.md). The main MATLAB generator is [`matlab/generate_epa_ofdm_dataset.m`](matlab/generate_epa_ofdm_dataset.m); imported splits are under `data/matlab_epa7_<count>pilots/`.

## 2. AttRNet base-paper replication

AttRNet-FC and AttRNet-Conv are trained to map the compact LS pilot grid to the full `[2, 72, 14]` channel. The implementation uses eight convolutional feature channels, three attention residual blocks, bilinear upsampling, and a 36×7 output convolution. The attention variants differ in their channel-attention excitation layers.

The reported test metric is complex-channel MSE: squared real and imaginary errors are summed per resource element, then averaged across the test samples and output grid. The table shows the completed 24- and 48-pilot EPA7 test results.

| Pilots | Model | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 24 | AttRNet-FC | 0.0655015 | 0.0255193 | 0.0114817 | 0.00633771 | 0.00449757 |
| 24 | AttRNet-Conv | 0.0655018 | 0.0255239 | 0.0114855 | 0.00634923 | 0.00451102 |
| 48 | AttRNet-FC | 0.0389337 | 0.0161118 | 0.00757006 | 0.00442765 | 0.00313416 |
| 48 | AttRNet-Conv | 0.0389175 | 0.0161130 | 0.00756809 | 0.00442008 | 0.00312695 |

The paper's MSE values in the comparison plots are digitized approximations from its figures, not tabulated source data. Our results are simulation results on this project's generated test splits. Per-SNR values, approximate paper points, and checkpoint references are in [`paper_vs_simulation_metrics.csv`](paper_vs_simulation_metrics.csv).

### AttRNet MSE plots

![24-pilot AttRNet-FC: paper and simulation MSE](runs/corrected_fc_24/comparison.png)

![24-pilot AttRNet-Conv: paper and simulation MSE](runs/corrected_conv_24/comparison.png)

![48-pilot AttRNet-FC: paper and simulation MSE](runs/corrected_fc_48/comparison.png)

![48-pilot AttRNet-Conv: paper and simulation MSE](runs/corrected_conv_48/comparison.png)

Training and evaluation entry points are [`train.py`](train.py) and [`evaluate.py`](evaluate.py). The best validation-MSE checkpoints are saved under `runs/corrected_*`.
The completed AttRNet runs used 100 epochs, Adam with learning rate `1e-3`, and batch size 128.

## 3. PACE-Net implementation

PACE-Net (Pilot-Attention Coefficient Estimator) estimates the full channel from noisy LS pilot values **and their time-frequency coordinates**. It estimates a channel from the supplied pilot pattern; it does not select or move pilot locations.

The model has two estimation branches:

1. **Latent coefficient and basis branch:** pilot tokens are encoded with self-attention. Eighteen learned latent queries decode complex coefficients arranged as 6 delay components by 3 Doppler components. Learned frequency and time bases expand those coefficients into a `[72, 14]` channel estimate.
2. **Attention-guided LS branch:** queries for all 1008 output-grid positions attend to the encoded pilots. Their per-head weights combine the original complex LS observations into another full-grid estimate.

A global pilot context conditions the grid queries and a gate that fuses the two estimates. A small convolutional residual network refines the fused channel. The output is `[B, 2, 72, 14]`, with real and imaginary components on the channel axis.

### PACE-Net architecture diagram

The image shows the 24-pilot example. Detailed tensor shapes, layer-by-layer operation, model purposes, and implementation notes are in [`PACENET.md`](PACENET.md).

![PACE-Net reference architecture](results/figures/PACE_Net_reference-1.png)

The default `pace_s` configuration uses token width 16, four attention heads, two pilot encoder blocks, one latent decoder block, six delay basis vectors, three Doppler basis vectors, both estimation branches, and residual refinement. It has 11,457 trainable parameters. The project implementation is in [`attrnet_ofdm/pacenet.py`](attrnet_ofdm/pacenet.py).

### PACE-Net training setup

PACE-Net was trained on the same MATLAB EPA7 datasets and train/validation/test splits as AttRNet. The completed 24- and 48-pilot runs used seed 2025, 100 epochs, batch size 128, AdamW with learning rate `1e-3` and weight decay `1e-2`, dropout 0.1, five warmup epochs followed by cosine decay. The best checkpoint is selected using the mean validation MSE across SNR groups, then evaluated on the held-out test split.

Training and evaluation scripts are [`train_pacenet.py`](train_pacenet.py) and [`evaluate_pacenet.py`](evaluate_pacenet.py). Run artifacts are under `runs/pacenet_24_pace_s_seed2025/` and `runs/pacenet_48_pace_s_seed2025/`.

### PACE-Net comparison with AttRNet

Each table compares models at the same pilot budget on the same EPA7 test split, using the same complex-MSE convention. These are single-seed results.

#### 24 pilots

| SNR | PACE-Net | AttRNet-FC | AttRNet-Conv |
| ---: | ---: | ---: | ---: |
| 0 dB | 0.062603 | 0.065501 | 0.065502 |
| 5 dB | 0.024404 | 0.025519 | 0.025524 |
| 10 dB | 0.009953 | 0.011482 | 0.011486 |
| 15 dB | 0.004236 | 0.006338 | 0.006349 |
| 20 dB | 0.002119 | 0.004498 | 0.004511 |

![24-pilot EPA7 test MSE versus SNR for PACE-Net and AttRNet](results/figures/pacenet_vs_attrnet_24pilots.png)

PACE-Net has lower MSE than both AttRNet variants at all five SNRs in this run. Its reduction versus AttRNet-FC ranges from 4.4% at 0–5 dB to 52.9% at 20 dB. Exact values are in [`results/pacenet_vs_attrnet_24pilots.csv`](results/pacenet_vs_attrnet_24pilots.csv).

#### 48 pilots

| SNR | PACE-Net | AttRNet-FC | AttRNet-Conv |
| ---: | ---: | ---: | ---: |
| 0 dB | 0.034932 | 0.038934 | 0.038917 |
| 5 dB | 0.014734 | 0.016112 | 0.016113 |
| 10 dB | 0.006164 | 0.007570 | 0.007568 |
| 15 dB | 0.002739 | 0.004428 | 0.004420 |
| 20 dB | 0.001425 | 0.003134 | 0.003127 |

![48-pilot EPA7 test MSE versus SNR for PACE-Net and AttRNet](results/figures/pacenet_vs_attrnet_48pilots.png)

PACE-Net has lower MSE than both AttRNet variants at all five SNRs in this run. Its reduction versus AttRNet-FC ranges from 8.6% at 5 dB to 54.5% at 20 dB. Exact values are in [`results/pacenet_vs_attrnet_48pilots.csv`](results/pacenet_vs_attrnet_48pilots.csv).

These results show the observed performance for the saved checkpoints and test split; they do not establish seed-independent gains or identify which PACE-Net component causes the difference. Multiple seeds and component ablations would be needed for those conclusions.

### Baseline comparison: 48 pilots

The following chart compares ChannelNet, ReEsNet, Channelformer, AttRNet-FC, AttRNet-Conv, and PACE-Net on the same 48-pilot EPA7 test split. Each SNR point uses 800 test samples. The plotted metric is complex-channel MSE, with squared real and imaginary errors summed. The per-SNR values are in [`results/baselines/comparison_48pilots.csv`](results/baselines/comparison_48pilots.csv).

![48-pilot EPA7 test MSE comparison for all evaluated models](results/baselines/figures/mse_snr_48pilots.png)

| Model | Mean MSE across five SNRs | MSE at 20 dB |
| --- | ---: | ---: |
| ChannelNet | 0.021264 | 0.003169 |
| ReEsNet | 0.013150 | 0.001822 |
| Channelformer | 0.015114 | 0.003578 |
| AttRNet-FC | 0.014035 | 0.003134 |
| AttRNet-Conv | 0.014029 | 0.003127 |
| PACE-Net | **0.011999** | **0.001425** |

These are single-run results from the saved checkpoints. PACE-Net has the lowest mean MSE and 20 dB MSE in this comparison; the table does not establish seed-independent performance. The full per-SNR comparison and model sample counts are recorded in the linked CSV.

## 4. Channel-robustness experiments

The robustness protocol trains each estimator on EPA7 and tests its saved checkpoint without retraining on EPA2, EPA4, and EPA7 test data. Each condition has 800 samples at each of 0, 5, 10, 15, and 20 dB. AttRNet and PACE-Net results are reported separately, with separate metrics and plots.

EPA2 and EPA4 in this project use the first two and four EPA taps as custom profiles because the paper does not describe how those variants were generated. EPA7 uses MATLAB LTE Toolbox's EPA profile. Results for these custom EPA2/EPA4 assumptions should not be interpreted as a complete specification of the paper's unpublished channel setup.

### AttRNet robustness

AttRNet results are in [`results/robustness_metrics.csv`](results/robustness_metrics.csv). The plots are saved individually for FC/Conv and pilot budget under `results/robustness_figures/`.

| AttRNet model | 24 pilots | 48 pilots |
| --- | --- | --- |
| FC | [EPA robustness plot](results/robustness_figures/robustness_fc_24pilots.png) | [EPA robustness plot](results/robustness_figures/robustness_fc_48pilots.png) |
| Conv | [EPA robustness plot](results/robustness_figures/robustness_conv_24pilots.png) | [EPA robustness plot](results/robustness_figures/robustness_conv_48pilots.png) |

### PACE-Net robustness

PACE-Net results are in [`results/pacenet_robustness_metrics.csv`](results/pacenet_robustness_metrics.csv). These are reported independently from AttRNet robustness results. PACE-Net MSE decreases as SNR increases for both pilot budgets; on these generated profiles, EPA2/EPA4 MSE is below EPA7 MSE across the tested SNR points. The full per-SNR values are in the CSV.

![PACE-Net 24-pilot robustness across EPA2, EPA4, and EPA7](results/robustness_figures/pacenet_robustness_24pilots.png)

![PACE-Net 48-pilot robustness across EPA2, EPA4, and EPA7](results/robustness_figures/pacenet_robustness_48pilots.png)

Robustness data are generated by [`matlab/generate_robustness_dataset.m`](matlab/generate_robustness_dataset.m). The MATLAB commands and separate evaluator commands are documented in [`matlab/README.md`](matlab/README.md). Python robustness evaluators are [`evaluate_robustness.py`](evaluate_robustness.py) and [`evaluate_pacenet_robustness.py`](evaluate_pacenet_robustness.py).

## 5. IRS-assisted SISO channel estimation

A first IRS-assisted OFDM workflow has now been added from the companion reference project. It creates a statistical frequency-domain effective channel, imports it into the same split format used by the current Python models, trains PACE-Net, and evaluates classical estimators. This IRS experiment uses a different channel model from the waveform-level EPA dataset above, so its results should not be presented as a direct matched comparison with the EPA runs.

For each subcarrier and OFDM symbol, the generator forms the effective SISO channel as

```text
H_eff = sqrt(P_direct) H_direct
      + sqrt(P_cascade / M) sum_m(phi_m * H_BR,m * H_RU,m)
```

The default has 64 reflecting elements, 24 pilots, 20,000 samples, 72 subcarriers, and 14 OFDM symbols. The RIS phase vector is random and fixed within each frame. A global channel-power scale is estimated on training samples and applied consistently to all splits. By default, the direct and cascaded components have equal average power. The generator also supports fixed or DFT-like phase patterns, phase quantization, grouped elements, a blocked direct link, and a harder delay profile. It is a statistical TDL simulation; it does not model geometric path loss, spatial correlation, or waveform-level CP/ISI/ICI effects.

### Generate, import, train, and evaluate

In MATLAB, generate and save the default v4 dataset:

```matlab
out = gen_ris_ofdm_dataset_v4();
save('ris_ofdm_dataset_v4_global.mat', '-struct', 'out', '-v7.3');
```

Then, from the project root, run:

```powershell
python import_ris_matlab_dataset.py --mat-file ris_ofdm_dataset_v4_global.mat --output data/ris_ofdm_v4_global
python train_pacenet.py --preset pace_s --pilots 24 --data-dir data/ris_ofdm_v4_global --epochs 100 --batch-size 128 --learning-rate 1e-3 --seed 2025 --output runs/pacenet_small_ris_v4_seed2025
python evaluate_pacenet.py --checkpoint runs/pacenet_small_ris_v4_seed2025/best.pt --data-dir data/ris_ofdm_v4_global --split test --output runs/pacenet_small_ris_v4_seed2025/test_metrics.json
python baselines_classical.py --data-dir data/ris_ofdm_v4_global --output results/ris_ofdm_v4_classical_baselines.csv
```

The importer writes `[sample, real/imaginary, frequency, time]` arrays and a manifest, so the existing `SavedOFDMDataset`, PACE-Net trainer, and evaluator can consume them. The classical script evaluates LS plus linear interpolation, train-statistics covariance LMMSE baselines, and a PDP-frequency LMMSE baseline. The generator, importer, and classical evaluator are now in this project; the IRS dataset and trained model outputs have not yet been generated here.

## Dataset, training, and model references

- [`DATA_GENERATION_README.md`](DATA_GENERATION_README.md): dataset assumptions, shapes, SNR allocation, and Python simulator.
- [`matlab/README.md`](matlab/README.md): MATLAB generation and robustness commands.
- [`attrnet_ofdm/model.py`](attrnet_ofdm/model.py): AttRNet-FC and AttRNet-Conv.
- [`attrnet_ofdm/pacenet.py`](attrnet_ofdm/pacenet.py): PACE-Net model and configuration presets.
- [`PACENET.md`](PACENET.md): complete PACE-Net architecture walkthrough and flowchart.
- [`matlab/gen_ris_ofdm_dataset_v4.m`](matlab/gen_ris_ofdm_dataset_v4.m) and [`import_ris_matlab_dataset.py`](import_ris_matlab_dataset.py): IRS data generation and import.
- [`baselines_classical.py`](baselines_classical.py): classical estimator baselines for imported OFDM data.
- `runs/corrected_*`: AttRNet checkpoints, configs, and paper-comparison plots.
- `runs/pacenet_*`: PACE-Net checkpoints, configs, training logs, and test metrics.
