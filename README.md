# BM_CMS — DNU-ViSpeech (`DNU-2Mix`) Speech Separation Benchmark

Fair, controlled, reproducible 200-epoch benchmark of unmodified monaural 2-speaker speech separation architectures (**SepFormer**, **Mamba-TasNet Size S**, **Conv-TasNet**, and **Mamba-TasNet Size S with Learnable Bidirectional Alpha**) on **DNU-2Mix** (`8 kHz`, `mode=min`, `mix_clean`, LibriMix-identical pairing & LUFS mixing).

## 1. Main Results — Loaded `best.pt` FP32 Test Benchmark (`DNU-2Mix 3.0s–10.0s`, `N = 3,000`)

Trained from scratch for 200 epochs at full utterance length (`random_crop_train: false`, `limit_training_signal_len: false`, `dynamic_mixing: false`, `bf16` + FP32 PIT SI-SNR loss on NVIDIA RTX PRO 6000 Blackwell 96 GB), then loaded from best-validation `best.pt` and evaluated strictly in **`fp32`** on all **`3,000` held-out test mixtures** (`dnu2mix_tt.csv`, speakers `023–026`, `5.4095 h`).

| Model | Params | SI-SDR (dB) | SI-SDRi (dB) | SDR (dB) | SDRi (dB) | Speed (`×RT`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SepFormer Vanilla** | `25.68M` | **10.8395** | **10.8382** | **11.6184** | **11.5063** | `218.2× (G4)` |
| **Mamba-TasNet Size S (`α / 1−α`)** | `7.93M` | `9.3803` | `9.3790` | `10.1118` | `9.9997` | `176.4× (A100)` |
| **Mamba-TasNet Size S (`0.5 / 0.5`)** | `7.93M` | `9.1138` | `9.1125` | `9.8762` | `9.7641` | **`460.0× (G4)`** |
| **Conv-TasNet Vanilla** | **`3.48M`** | `9.1040` | `9.1027` | `9.8024` | `9.6903` | `151.5× (A30*)` |

> **Key Takeaways (`3.0s–10.0s`):**
> - **Separation Quality:** Unmodified **SepFormer** leads **Mamba-TasNet Size S (`0.5/0.5`)** by **`+1.7257 dB` mean SI-SDR** (`10.8395` vs. `9.1138 dB`) and **`+1.7633 dB` median SI-SDR** (`11.8671` vs. `10.1038 dB`), with **`67.13%`** vs. **`51.53%`** of test mixtures exceeding `10 dB` SI-SDR.
> - **Learnable Bidirectional Fusion (`+16` params):** Replacing fixed `0.5/0.5` averaging with per-layer **`α_l / (1−α_l)`** lifted **Mamba-TasNet Size S** test quality by **`+0.2665 dB` SI-SDR / SI-SDRi** (`9.3803` vs. `9.1138 dB`) and **`+3.30%`** mixtures `≥ 10 dB` (`54.83%` vs. `51.53%`) at identical VRAM (`407.1 MiB`).
> - **Efficiency:** **Conv-TasNet** achieves **`9.1040 dB` mean SI-SDR** (virtually tied with **Mamba-S `0.5/0.5`** `9.1138 dB`) with **`2.28×` fewer params** (`3.48M` vs. `7.93M`) and **`203.9 MiB`** peak VRAM (`3.78×` smaller than SepFormer's `769.8 MiB`). On the same dedicated G4 GPU, **Mamba-S** runs **`2.11×` faster** than SepFormer (`14.11` vs. `29.75 ms/utt`).
>
> *\*Inference speed depends on GPU hardware: **SepFormer** and **Mamba-S (`0.5/0.5`)** on dedicated **RTX PRO 6000 Blackwell (G4)**; **Mamba-S (`α/1−α`)** on dedicated **A100-SXM4-40GB**; **Conv-TasNet** on shared lab **NVIDIA A30**.*

---

## 1b. `DNU-2Mix-8s-4k` Track (`4,000 / 1,000 / 1,000`, `3.0s–8.0s`, `eval_every=1`) — **3/3 Complete**

Prefix slice from `DNU-2Mix-8s-13.9k` (`8 kHz`, `mode=min`, `mix_clean`, unique cross-speaker pairs verified, speaker-disjoint `17 / 3 / 4`; audit in [`dataset/dnu2mix_8s_4k/dnu2mix_audit.json`](dataset/dnu2mix_8s_4k/dnu2mix_audit.json)). All 3 models loaded from best-validation `best.pt` and evaluated in **`fp32`** on all **`1,000` held-out test mixtures** (`1.6523 h`) with a **15-sample matched audio manifest**:

| Model | Params | Best Valid (Ep) | Test SI-SDR (mean / med) | Test SI-SDRi | Test SDR | Test SDRi | `≥ 10 dB` | Speed (`×RT`)* | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SepFormer Vanilla** | `25.68M` | **`10.4235 dB`** (`Ep 94`) | **`9.9176 / 10.7827`** | **`9.9241`** | **`10.5205`** | **`10.4058`** | **`62.80%`** | `241.8× (MI300X)` | `875.7 MiB` |
| **Conv-TasNet Vanilla** | **`3.48M`** | `8.9324 dB` (`Ep 81`) | `8.5014 / 8.9481` | `8.5079` | `9.0746` | `8.9599` | `27.90%` | `256.5× (A30*)` | **`174.4 MiB`** |
| **Mamba-TasNet Size S (`0.5 / 0.5`)** | `7.93M` | `7.8453 dB` (`Ep 124`) | `8.2357 / 8.9088` | `8.2422` | `8.8124` | `8.6977` | `27.30%` | `96.9× (A30*)` | `395.4 MiB` |

> **Key Takeaways (`DNU-2Mix-8s-4k`):** **SepFormer** leads **Conv-TasNet** by **`+1.4162 dB`** and **Mamba-S (`0.5/0.5`)** by **`+1.6819 dB`** mean SI-SDR (`62.80%` vs. `27.90%` / `27.30%` mixtures `≥ 10 dB`). **Conv-TasNet** edges **Mamba-S** by `+0.2657 dB` mean SI-SDR (`+0.0393 dB` median) with **`2.28×` fewer params** and **`2.27×` lower peak VRAM**. *\*Inference hardware: SepFormer on **AMD Instinct MI300X VF** (ROCm 7.1, `24.606 ms/utt`); Conv-TasNet (`23.191 ms/utt`) & Mamba-S (`61.381 ms/utt`) on shared lab **NVIDIA A30**.*

---

## 1c. `DNU-2Mix-8s-13.9k` Track (`13,900 / 3,000 / 3,000`, `3.0s–8.0s`) — **2/3 Complete**

Libri2Mix `train-100`-matched scale (`8 kHz`, `mode=min`, `mix_clean`, unique cross-speaker pairs verified, speaker-disjoint `17 / 3 / 4`; audit in [`dataset/dnu2mix_8s_13k9/dnu2mix_audit.json`](dataset/dnu2mix_8s_13k9/dnu2mix_audit.json)). Completed models evaluated in **`fp32`** on all **`3,000` held-out test mixtures** (`17,803.22 s`) with a **15-sample matched audio manifest**:

| Model | Params | Best Valid (Ep) | Test `SI-SDR` (Mean / Med) | Test `SI-SDRi` (Mean / Med) | Test `SDR` (Mean) | Test `SDRi` (Mean) | `≥ 10 dB` | Speedup (MI300X) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SepFormer Vanilla** | `25,679,361` | `11.3114 dB` (`Ep 060`) | **`11.0827` / `11.8301 dB`** | **`11.0857` / `11.8316 dB`** | **`11.6462 dB`** | **`11.5273 dB`** | **`72.37%`** | `241.37×` (`24.587 ms`) | `883.2 MiB` |
| **Conv-TasNet Vanilla** | `3,475,121` | `8.4085 dB` (`Ep 141`) | **`9.6441` / `10.1569 dB`** | **`9.6472` / `10.1594 dB`** | **`10.2143 dB`** | **`10.0955 dB`** | **`53.10%`** | **`1,092.05×` (`5.434 ms`)** | **`370.9 MiB`** |
| Mamba-TasNet S (`0.5/0.5`) | `7,926,528` | `9.265 dB` (`Ep 081`, paused) | — | — | — | — | — | — | — |

> **Key Takeaways (`DNU-2Mix-8s-13.9k`):** Both **SepFormer** (`11.0827 dB`, `+1.1651 dB` vs. `4k`) and **Conv-TasNet** (`9.6441 dB`, `+1.1427 dB` vs. `4k`) set all-time track highs on their respective architectures. Note: Conv-TasNet ran Ep `1–79` with `eval_every=5` on lab `3× A30` and Ep `80–200` with `eval_every=1` on `MI300X` (`torch.compile(dynamic=True)`).

---

## 1d. `DNU-2Mix-4s-13.9k` Track (`13,900 / 3,000 / 3,000`, fixed `4.000s`, `eval_every=1`) — **3/3 Complete**

Fixed-length `4.000s` (`32,000` samples @ `8 kHz`, max-RMS sliding-window crop, `mode=min`, `mix_clean`, unique cross-speaker pairs verified, speaker-disjoint `17 / 3 / 4`; audit in [`dataset/dnu2mix_4s_13k9/dnu2mix_audit.json`](dataset/dnu2mix_4s_13k9/dnu2mix_audit.json)). All 3 models loaded from best-validation `best.pt` and evaluated in **`fp32`** on all **`3,000` held-out test mixtures** (`12,000.0 s`) with a **15-sample matched audio manifest**:

| Model | Params | Best Valid (Ep) | Test `SI-SDR` (Mean / Med) | Test `SI-SDRi` (Mean / Med) | Test `SDR` (Mean) | Test `SDRi` (Mean) | `≥ 10 dB` | Speedup | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SepFormer Vanilla** | `25,679,361` | **`12.0295 dB`** (`Ep 093`) | **`9.3858` / `9.5183 dB`** | **`9.3883` / `9.5445 dB`** | **`10.2891 dB`** | **`10.1165 dB`** | **`43.43%`** | `80.13×` (`49.919 ms`, A30) | `560.2 MiB` |
| **Mamba-TasNet S (`0.5/0.5`)** | `7,926,528` | `9.5133 dB` (`Ep 059`) | `7.5597` / `8.5678 dB` | `7.5622` / `8.6023 dB` | `8.5490 dB` | `8.3765 dB` | `32.17%` | `68.29×` (`58.577 ms`, shared A30*) | `392.9 MiB` |
| **Conv-TasNet Vanilla** | **`3,475,121`** | `8.8371 dB` (`Ep 070`) | `7.5209` / `7.9653 dB` | `7.5234` / `7.9656 dB` | `8.3262 dB` | `8.1537 dB` | `22.63%` | **`220.25×` (`18.161 ms`, shared A30*)** | **`119.1 MiB`** |

> **Key Takeaways (`DNU-2Mix-4s-13.9k`):** **SepFormer** leads **Mamba-S (`0.5/0.5`)** by **`+1.8261 dB`** and **Conv-TasNet** by **`+1.8649 dB`** mean SI-SDR (`43.43%` vs. `32.17%` / `22.63%` mixtures `≥ 10 dB`). Across all 3 models, fixed max-RMS `4.000s` cropping produces harder test mixtures than variable-length `3.0s–8.0s` (`SepFormer`: `9.3858` vs. `11.0827 dB`, `Conv-TasNet`: `7.5209` vs. `9.6441 dB`) because high-energy speech overlap is concentrated into the cropped window. Note: `SepFormer` ran Ep `1–32` on `MI300X` (`eff_bs=8`), Ep `33–35` on `3× A30` (`eff_bs=9`), Ep `36–136` on `1× A30` (`eff_bs=8`), and Ep `137–200` on `3× A30` (`eff_bs=9`); eval ran on dedicated `A30` (GPU `2`).

---

## 2. Quantitative Visualizations (300 DPI, Generated from Verified Logs & CSVs)

All figures below are generated deterministically by [`scripts/generate_plots.py`](scripts/generate_plots.py) directly from `metrics.jsonl`, `test_metrics.json`, and `test_results.csv`.

<p align="center">
  <img src="assets/figures/dnu2mix_3_10s_training_curves.png" width="95%" alt="200-Epoch Training and Validation Curves"/>
</p>

<p align="center">
  <img src="assets/figures/dnu2mix_3_10s_test_comparison.png" width="95%" alt="FP32 Test Quality vs Efficiency Summary"/>
</p>

<p align="center">
  <img src="assets/figures/dnu2mix_3_10s_test_distributions.png" width="95%" alt="Sample-Level SI-SDR Distribution and Empirical CDF"/>
</p>

---

## 3. Ablation — Mamba-TasNet Size S: Fixed `0.5 / 0.5` vs Learnable `α / (1 − α)`

Controlled ablation replacing fixed bidirectional averaging (`0.5·h_fwd + 0.5·h_bwd`) across all 16 BiMamba layers with a learnable per-layer scalar gate `α_l·h_fwd + (1 − α_l)·h_bwd` (`α_l = σ(w_l)`, initialized at `0.5`, `+16` params; identical `DNU-2Mix 3.0s–10.0s` data, `seed=1234`, `eff_bs=16`, evaluated in **`fp32`** on all `3,000` test mixtures with the same 15-sample manifest).

| Variant | Fusion Rule | Params | Best Valid SI-SDR (Ep 60) | Test SI-SDR Mean / Med | Test SI-SDRi Mean / Med | Test SDR Mean / Med | `% ≥ 10 dB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`0.5 / 0.5`)** | `0.5·fwd + 0.5·bwd` | `7,926,528` | **10.3035 dB** | `9.1138 / 10.1038` | `9.1125 / 10.1011` | `9.8762 / 10.6486` | `51.53%` |
| **Learnable (`α / 1−α`)** | `α_l·fwd + (1−α_l)·bwd` | `7,926,544` *(+16)* | `10.0895 dB` | **`9.3803 / 10.3132`** | **`9.3790 / 10.3103`** | **`10.1118 / 10.8216`** | **`54.83%`** |
| **Delta (`α − 0.5`)** | — | `+16` | `-0.2140 dB` | **`+0.2665 / +0.2094`** | **`+0.2665 / +0.2092`** | **`+0.2356 / +0.1730`** | **`+3.30%`** |

<p align="center">
  <img src="assets/figures/dnu2mix_3_10s_mamba_alpha_weights.png" width="95%" alt="Learned Bidirectional Fusion Weights Across 16 BiMamba Layers"/>
</p>

<details>
<summary>Per-Layer Learned Fusion Weights (<code>learned_alphas.json</code>, 16 BiMamba Layers)</summary>

| Layer | `best.pt` Ep 60 `α` (Fwd) | `best.pt` Ep 60 `1−α` (Bwd) | `latest.pt` Ep 200 `α` (Fwd) | `latest.pt` Ep 200 `1−α` (Bwd) |
| :---: | :---: | :---: | :---: | :---: |
| `L01` | `0.4862` | `0.5138` | `0.4846` | `0.5154` |
| `L02` | `0.4957` | `0.5043` | `0.5006` | `0.4994` |
| `L03` | `0.5017` | `0.4983` | `0.5098` | `0.4902` |
| `L04` | `0.5098` | `0.4902` | `0.5138` | `0.4862` |
| `L05` | `0.5104` | `0.4896` | `0.5145` | `0.4855` |
| `L06` | `0.5123` | `0.4877` | `0.5245` | `0.4755` |
| `L07` | `0.5132` | `0.4868` | `0.5223` | `0.4777` |
| `L08` | `0.4961` | `0.5039` | `0.4962` | `0.5038` |
| `L09` | `0.4942` | `0.5058` | `0.4947` | `0.5053` |
| `L10` | `0.5026` | `0.4974` | `0.5049` | `0.4951` |
| `L11` | `0.5015` | `0.4985` | `0.5046` | `0.4954` |
| `L12` | `0.5027` | `0.4973` | `0.5041` | `0.4959` |
| `L13` | `0.5026` | `0.4974` | `0.5069` | `0.4931` |
| `L14` | `0.5007` | `0.4993` | `0.5059` | `0.4941` |
| `L15` | `0.5029` | `0.4971` | `0.5059` | `0.4941` |
| `L16` | `0.5064` | `0.4936` | `0.5120` | `0.4880` |

*Summary — `best.pt` (Ep 60): min `0.4862`, max `0.5132`, mean `0.5024`; `latest.pt` (Ep 200): min `0.4846`, max `0.5245`, mean `0.5066`.*

</details>

### Ongoing Runs & Next Dataset Track (`DNU-2Mix-8s-13.9k`)

- **`DNU-2Mix-8s-13.9k (3.0s–8.0s, 13,900 / 3,000 / 3,000, Libri2Mix train-100 size)`:** Generated & audited (`speaker_disjoint_verified: true`, `0` duplicate train pairs, [`dataset/dnu2mix_8s_13k9/dnu2mix_audit.json`](dataset/dnu2mix_8s_13k9/dnu2mix_audit.json)).
  - **Conv-TasNet Vanilla (`3.48M`, `eff_bs=24`, `eval_every=5`):** **Training** on lab `3× NVIDIA A30` (`tmux: conv-13k9`).
  - **SepFormer / Mamba-TasNet:** queued under isolated run directories.
- **Note on paused experiments:** `Mamba-TasNet Size M (α/1−α)` on `3.0s–10.0s` stopped at Ep `74/200` (best valid `9.198 dB`, local backup preserved); `DNU-2Mix-8s (3,900)` paused at Ep `31/200` in favor of `13.9k`.

---

## 4. Benchmark Overview & Model Architectures

<p align="center">
  <img src="assets/architecture_overview.png" width="92%" alt="DNU-2Mix Benchmark Overview"/>
</p>

<p align="center">
  <img src="assets/architecture_mamba_tasnet_s.png" width="48%" alt="Mamba-TasNet Size S Architecture"/>
  <img src="assets/architecture_sepformer.png" width="48%" alt="SepFormer Vanilla Architecture"/>
</p>

### Detailed FP32 Test & Efficiency Breakdown

| Metric | **SepFormer Vanilla** | **Mamba-TasNet S (`α / 1−α`)** | **Mamba-TasNet S (`0.5 / 0.5`)** | **Conv-TasNet Vanilla** |
| :--- | :---: | :---: | :---: | :---: |
| **Exact Parameters** | `25,679,361` | `7,926,544` | `7,926,528` | **`3,475,121`** |
| **Train Effective Batch (`eff_bs`)** | `8` | `16` | `16` | `24` |
| **Best Valid Ckpt (`SI-SDR`)** | `Ep 155` (**12.0697 dB**) | `Ep 60` (`10.0895 dB`) | `Ep 60` (`10.3035 dB`) | `Ep 110` (`9.9964 dB`) |
| **Test SI-SDR Median** | **11.8671 dB** | `10.3132 dB` | `10.1038 dB` | `9.7232 dB` |
| **Test SI-SDRi Median** | **11.8621 dB** | `10.3103 dB` | `10.1011 dB` | `9.7317 dB` |
| **Test SDR Median** | **12.3874 dB** | `10.8216 dB` | `10.6486 dB` | `10.3046 dB` |
| **Test SDRi Median** | **12.2704 dB** | `10.6999 dB` | `10.5229 dB` | `10.1946 dB` |
| **Mixtures `≥ 10 dB` SI-SDR** | **67.13%** | `54.83%` | `51.53%` | `45.83%` |
| **Inference Latency (`ms/utt`)*** | `29.749 (G4)` | `36.804 (A100)` | **`14.113 (G4)`** | `42.840 (A30*)` |
| **Realtime Speedup (`×RT`)*** | `218.20× (G4)` | `176.38× (A100)` | **`459.95× (G4)`** | `151.53× (A30*)` |
| **Eval Peak VRAM (`MiB`)** | `769.8` | `407.1` | `407.1` | **`203.9`** |

<details>
<summary>Verified Training Hyperparameters & Environment Controls (<code>resolved_config.yaml</code>)</summary>

| Parameter | **SepFormer Vanilla** | **Mamba-TasNet Size S** |
| :--- | :---: | :---: |
| **Resolved Config** | [`resolved_config.yaml`](experiments/dnu2mix_3_10s/sepformer/resolved_config.yaml) | [`resolved_config.yaml`](experiments/dnu2mix_3_10s/mamba_tasnet_s/resolved_config.yaml) |
| **Parameters (`total`)** | `25,679,361` | `7,926,528` |
| **Encoder / Decoder** | `N=256, L=16, stride=8` | `N=256, L=16, stride=8` |
| **MaskNet Core** | `2` Dual-Path layers (`K=250`, `8` intra + `8` inter Transformer blocks, `nhead=8`, `d_ffn=1024`, fast SDPA) | `16` Bidirectional Mamba layers (`d_model=256`, `d_state=16`, `expand=2`, `d_conv=4`, `rms_norm=true`, `0.5/0.5` fwd/bwd) |
| **Length & Cropping** | Full utterance length (`3.2s–9.98s`), `random_crop_train: false`, `limit_training_signal_len: false` | Full utterance length (`3.2s–9.98s`), `random_crop_train: false`, `limit_training_signal_len: false` |
| **Augmentation** | GPU `SpeedPerturb(speeds=[95, 100, 105])`, fixed mixtures (`dynamic_mixing: false`) | GPU `SpeedPerturb(speeds=[95, 100, 105])`, fixed mixtures (`dynamic_mixing: false`) |
| **Precision & Loss** | `bf16` autocast + **FP32 PIT SI-SNR loss**, `clip_grad_norm: 5.0` | `bf16` autocast + **FP32 PIT SI-SNR loss**, `clip_grad_norm: 5.0` |
| **Optimizer & Schedule** | Adam (`lr=1.5e-4`, `3`-ep warmup, cosine decay to `1%`) | Adam (`lr=2.5e-4`, `3`-ep warmup, cosine decay to `1%`) |
| **Batch / Epochs / Seed** | `batch_size=8`, `200` epochs, `seed=1234`, `eval_every_epochs=5` | `batch_size=16`, `200` epochs, `seed=1234`, `eval_every_epochs=5` |
| **CuDNN / Memory Controls** | `cudnn.benchmark=False`, length-bucketed batching, `expandable_segments:True` | `cudnn.benchmark=False`, length-bucketed batching, `expandable_segments:True` |

</details>

---

## 5. Dataset Protocol — `DNU-2Mix (3.0s–10.0s, 8 kHz, min, mix_clean)`

Generated via [`dataset/scripts/generate_dnu2mix.sh`](dataset/scripts/generate_dnu2mix.sh) following LibriMix conventions (`random.seed(72)`, speaker-disjoint partitions, `pyloudnorm` integrated LUFS ∈ `[-33, -25] dB`, `scipy.signal.resample_poly`, PCM-16 linearity verified in [`dataset/dnu2mix_3_10s/dnu2mix_audit.json`](dataset/dnu2mix_3_10s/dnu2mix_audit.json)):

| Split | Speakers (Disjoint) | Mixtures | Total Hours | Min Dur (s) | Median Dur (s) | Max Dur (s) | Input SNR Mean ± Std (dB) | Max PCM-16 Linearity Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `18` (`001–018`) | `7,900` | `15.0479 h` | `3.2131` | `6.5494` | `9.9840` | `0.0226 ± 3.5329` | `3.1 × 10^-5` |
| **`dev`** | `4` (`019–022`) | `3,000` | `6.3477 h` | `4.5410` | `7.6800` | `9.9410` | `-0.0993 ± 3.3536` | `3.1 × 10^-5` |
| **`test`** | `4` (`023–026`) | `3,000` | `5.4095 h` | `3.4004` | `6.3347` | `9.8402` | `0.0281 ± 3.2617` | `3.1 × 10^-5` |

---

## 6. Pretrained Checkpoints & Matched Audio Samples (GitHub Releases)

Checkpoints and 15-sample PIT-aligned WAV comparisons (`samples_manifest.csv` shares the exact same 15 test mixture IDs across models) are published via GitHub Releases:

| Model | Release Tag | Checkpoint (`best.pt`) | Audio Samples (`15` mixtures) | Details |
| :--- | :--- | :--- | :--- | :--- |
| **SepFormer Vanilla** | [`v1.0-dnu2mix-3-10s-sepformer`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-3-10s-sepformer) | [`sepformer_dnu2mix_3_10s_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-sepformer/sepformer_dnu2mix_3_10s_best.pt) (`304.2 MiB`) | [`sepformer_dnu2mix_3_10s_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-sepformer/sepformer_dnu2mix_3_10s_audio_samples.tar.gz) (`6.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_3_10s/sepformer/CHECKPOINT.md) |
| **Mamba-TasNet S (`α / 1−α`)** | [`v1.0-dnu2mix-3-10s-mamba-s-alpha`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-3-10s-mamba-s-alpha) | [`mambatasnet_s_alpha_dnu2mix_3_10s_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s-alpha/mambatasnet_s_alpha_dnu2mix_3_10s_best.pt) (`91.1 MiB`) | [`mambatasnet_s_alpha_dnu2mix_3_10s_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s-alpha/mambatasnet_s_alpha_dnu2mix_3_10s_audio_samples.tar.gz) (`6.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_3_10s/mamba_tasnet_s_alpha/CHECKPOINT.md) |
| **Mamba-TasNet Size S (`0.5 / 0.5`)** | [`v1.0-dnu2mix-3-10s-mamba-s`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-3-10s-mamba-s) | [`mambatasnet_s_dnu2mix_3_10s_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s/mambatasnet_s_dnu2mix_3_10s_best.pt) (`91.1 MiB`) | [`mambatasnet_s_dnu2mix_3_10s_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s/mambatasnet_s_dnu2mix_3_10s_audio_samples.tar.gz) (`6.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_3_10s/mamba_tasnet_s/CHECKPOINT.md) |
| **Conv-TasNet Vanilla** | [`v1.0-dnu2mix-3-10s-convtasnet`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-3-10s-convtasnet) | [`convtasnet_dnu2mix_3_10s_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-convtasnet/convtasnet_dnu2mix_3_10s_best.pt) (`39.9 MiB`) | [`convtasnet_dnu2mix_3_10s_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-convtasnet/convtasnet_dnu2mix_3_10s_audio_samples.tar.gz) (`6.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_3_10s/conv_tasnet/CHECKPOINT.md) |
| **SepFormer Vanilla (`8s-4k`)** | [`v1.0-dnu2mix-8s-4k-sepformer`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-4k-sepformer) | [`sepformer_dnu2mix_8s_4k_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-sepformer/sepformer_dnu2mix_8s_4k_best.pt) (`304.2 MiB`) | [`sepformer_dnu2mix_8s_4k_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-sepformer/sepformer_dnu2mix_8s_4k_audio_samples.tar.gz) (`5.5 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_8s_4k/sepformer/CHECKPOINT.md) |
| **Conv-TasNet Vanilla (`8s-4k`)** | [`v1.0-dnu2mix-8s-4k-convtasnet`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-4k-convtasnet) | [`convtasnet_dnu2mix_8s_4k_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-convtasnet/convtasnet_dnu2mix_8s_4k_best.pt) (`39.9 MiB`) | [`convtasnet_dnu2mix_8s_4k_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-convtasnet/convtasnet_dnu2mix_8s_4k_audio_samples.tar.gz) (`5.5 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_8s_4k/conv_tasnet/CHECKPOINT.md) |
| **Mamba-TasNet Size S (`8s-4k`)** | [`v1.0-dnu2mix-8s-4k-mamba-s`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-4k-mamba-s) | [`mambatasnet_s_dnu2mix_8s_4k_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-mamba-s/mambatasnet_s_dnu2mix_8s_4k_best.pt) (`91.1 MiB`) | [`mambatasnet_s_dnu2mix_8s_4k_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-mamba-s/mambatasnet_s_dnu2mix_8s_4k_audio_samples.tar.gz) (`5.5 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_8s_4k/mamba_tasnet_s/CHECKPOINT.md) |
| **SepFormer Vanilla (`8s-13.9k`)** | [`v1.0-dnu2mix-8s-13k9-sepformer`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-13k9-sepformer) | [`sepformer_dnu2mix_8s_13k9_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-13k9-sepformer/sepformer_dnu2mix_8s_13k9_best.pt) (`304.2 MiB`) | [`sepformer_dnu2mix_8s_13k9_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-13k9-sepformer/sepformer_dnu2mix_8s_13k9_audio_samples.tar.gz) (`6.0 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_8s_13k9/sepformer/CHECKPOINT.md) |
| **Conv-TasNet Vanilla (`8s-13.9k`)** | [`v1.0-dnu2mix-8s-13k9-convtasnet`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-13k9-convtasnet) | [`convtasnet_dnu2mix_8s_13k9_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-13k9-convtasnet/convtasnet_dnu2mix_8s_13k9_best.pt) (`39.9 MiB`) | [`convtasnet_dnu2mix_8s_13k9_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-13k9-convtasnet/convtasnet_dnu2mix_8s_13k9_audio_samples.tar.gz) (`6.0 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_8s_13k9/conv_tasnet/CHECKPOINT.md) |
| **Conv-TasNet Vanilla (`4s-13.9k`)** | [`v1.0-dnu2mix-4s-13k9-convtasnet`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-4s-13k9-convtasnet) | [`convtasnet_dnu2mix_4s_13k9_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-4s-13k9-convtasnet/convtasnet_dnu2mix_4s_13k9_best.pt) (`39.9 MiB`) | [`convtasnet_dnu2mix_4s_13k9_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-4s-13k9-convtasnet/convtasnet_dnu2mix_4s_13k9_audio_samples.tar.gz) (`4.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_4s_13k9/conv_tasnet/CHECKPOINT.md) |
| **Mamba-TasNet Size S (`4s-13.9k`)** | [`v1.0-dnu2mix-4s-13k9-mamba-s`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-4s-13k9-mamba-s) | [`mambatasnet_s_dnu2mix_4s_13k9_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-4s-13k9-mamba-s/mambatasnet_s_dnu2mix_4s_13k9_best.pt) (`91.1 MiB`) | [`mambatasnet_s_dnu2mix_4s_13k9_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-4s-13k9-mamba-s/mambatasnet_s_dnu2mix_4s_13k9_audio_samples.tar.gz) (`4.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_4s_13k9/mamba_tasnet_s/CHECKPOINT.md) |
| **SepFormer Vanilla (`4s-13.9k`)** | [`v1.0-dnu2mix-4s-13k9-sepformer`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-4s-13k9-sepformer) | [`sepformer_dnu2mix_4s_13k9_best.pt`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-4s-13k9-sepformer/sepformer_dnu2mix_4s_13k9_best.pt) (`304.2 MiB`) | [`sepformer_dnu2mix_4s_13k9_audio_samples.tar.gz`](https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-4s-13k9-sepformer/sepformer_dnu2mix_4s_13k9_audio_samples.tar.gz) (`4.1 MiB`) | [`CHECKPOINT.md`](experiments/dnu2mix_4s_13k9/sepformer/CHECKPOINT.md) |

---

## 7. Repository Structure

```text
BM_CMS/
├── README.md
├── assets/
│   ├── architecture_{overview,conv_tasnet,mamba_tasnet_s,sepformer}.png
│   └── figures/
│       ├── dnu2mix_3_10s_training_curves.png
│       ├── dnu2mix_3_10s_test_comparison.png
│       ├── dnu2mix_3_10s_test_distributions.png
│       └── dnu2mix_3_10s_mamba_alpha_weights.png
├── dataset/
│   ├── dnu2mix_3_10s/dnu2mix_audit.json
│   ├── dnu2mix_8s_13k9/dnu2mix_audit.json
│   ├── dnu2mix_8s_4k/dnu2mix_audit.json
│   └── scripts/{generate_dnu2mix.sh,generate_dnu2mix_8s_13k9.sh,create_dnu_metadata.py,create_dnu2mix_metadata.py,create_dnu2mix_from_metadata.py,create_dnu2mix_8s_4k_subset.py}
├── experiments/
│   ├── dnu2mix_8s_4k/
│   │   ├── conv_tasnet/
│   │   │   ├── CHECKPOINT.md, resolved_config.yaml, model_params.json
│   │   │   ├── metrics.jsonl, train_log.txt
│   │   │   └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log}
│   │   ├── mamba_tasnet_s/
│   │   │   ├── CHECKPOINT.md, resolved_config.yaml, model_params.json
│   │   │   ├── metrics.jsonl, train_log.txt
│   │   │   └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log}
│   │   └── sepformer/
│   │       ├── CHECKPOINT.md, resolved_config.yaml, model_params.json
│   │       ├── metrics.jsonl, train_log.txt
│   │       └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log}
│   └── dnu2mix_3_10s/
│       ├── conv_tasnet/
│       │   ├── CHECKPOINT.md, resolved_config.yaml, model_params.json
│       │   ├── metrics.jsonl, train_log.txt
│       │   └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log}
│       ├── mamba_tasnet_s/
│       │   ├── CHECKPOINT.md, resolved_config.yaml, model_params.json, gpu_benchmark.json
│       │   ├── metrics.jsonl, train_log.txt
│       │   └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log}
│       ├── mamba_tasnet_s_alpha/
│       │   ├── CHECKPOINT.md, resolved_config.yaml, model_params.json
│       │   ├── metrics.jsonl, train_log.txt
│       │   └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log,learned_alphas.json}
│       └── sepformer/
│           ├── CHECKPOINT.md, resolved_config.yaml, gpu_benchmark_10s.json
│           ├── metrics.jsonl, train_log.txt
│           └── test_eval_fp32/{test_metrics.json,test_results.csv,samples_manifest.csv,test_eval_fp32.log}
└── scripts/
    └── generate_plots.py
```

### Re-generating Figures

```bash
uv run --with matplotlib --with numpy python scripts/generate_plots.py
```
