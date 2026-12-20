# Mamba-TasNet Size S (`Learnable α / 1−α`, `DNU-2Mix 3.0s–10.0s`) — Checkpoint & Audio Samples

- **Architecture:** Controlled ablation of Mamba-TasNet Size S (`7,926,544` parameters, **`+16`** learnable per-layer scalar `alpha_logit` parameters initialized at `0.0 → α = σ(0) = 0.5`; fusion `α_l·h_fwd + (1 − α_l)·h_bwd` across all 16 BiMamba layers)
- **Best Checkpoint:** Epoch `60 / 200` (`best valid SI-SDR = 10.0895 dB`, `valid SI-SDRi = 10.0876 dB`)
- **FP32 Test Set (`3,000` held-out mixtures, matched 15-sample manifest):** `SI-SDR = 9.3803 dB` (median `10.3132 dB`, **`+0.2665 dB`** vs. fixed `0.5/0.5`), `SI-SDRi = 9.3790 dB` (median `10.3103 dB`), `SDR = 10.1118 dB` (median `10.8216 dB`), `SDRi = 9.9997 dB` (median `10.6999 dB`), `54.83% ≥ 10 dB`, `peak VRAM = 407.1 MiB`
- **Inference Speed Note:** `36.804 ms/utt` (`RTF = 0.00567`, `176.38× realtime`) measured on **NVIDIA A100-SXM4-40GB** (baseline `14.113 ms/utt` and SepFormer `29.749 ms/utt` were measured on **RTX PRO 6000 Blackwell 96 GB**).
- **Learned `α_l` Summary:** Saved per layer in [`test_eval_fp32/learned_alphas.json`](test_eval_fp32/learned_alphas.json) (`best Ep 60`: `0.4862 – 0.5132`, mean `0.5024`; `latest Ep 200`: `0.4846 – 0.5245`, mean `0.5066`).

## GitHub Release Assets (`v1.0-dnu2mix-3-10s-mamba-s-alpha`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `mambatasnet_s_alpha_dnu2mix_3_10s_best.pt` | `95,504,129` bytes (`~91.1 MiB`) | `db802bc26c97c2534569e56d75ae8f8653432e87dea814e1a82bd2d9ee391435` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s-alpha/mambatasnet_s_alpha_dnu2mix_3_10s_best.pt |
| `mambatasnet_s_alpha_dnu2mix_3_10s_audio_samples.tar.gz` | `6,406,068` bytes (`~6.1 MiB`) | `a56539b186aff2f6ca98c22e1cf9860711663dc6f39315362d67892b5c29af5c` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s-alpha/mambatasnet_s_alpha_dnu2mix_3_10s_audio_samples.tar.gz |
