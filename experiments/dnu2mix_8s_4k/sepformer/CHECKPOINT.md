# SepFormer Vanilla (`DNU-2Mix-8s-4k`) — Checkpoint & Audio Samples

- **Dataset:** `DNU-2Mix-8s-4k` (`4,000` train / `1,000` dev / `1,000` test, `3.0s–8.0s`, `8 kHz`, `mode=min`, `mix_clean`, prefix slice from `DNU-2Mix-8s-13.9k`, speaker-disjoint `17 / 3 / 4`, unique pairs verified)
- **Architecture:** Unmodified SepFormer Vanilla (`25,679,361` parameters; `N=256, L=16, stride=8, 2` Dual-Path layers, `K=250`, `8` intra + `8` inter Transformer blocks, `nhead=8`, `d_ffn=1024`, fast SDPA)
- **Training:** `200` epochs, full utterance length (`random_crop_train: false`, `limit_training_signal_len: false`), `bf16` + FP32 PIT loss, fixed `eff_bs=8`, `eval_every_epochs=1`, `nonfinite=0` (Ep `1–10` on `1× NVIDIA A30`, `bs=1, ga=8`; Ep `11–200` resumed on `AMD Instinct MI300X VF 192 GiB`, ROCm 7.1, `bs=8, ga=1`, `cudnn.enabled=False`)
- **Best Checkpoint:** Epoch `94 / 200` (`best valid SI-SDR = 10.4235 dB`, `valid SI-SDRi = 10.4253 dB`)
- **FP32 Test Set (`1,000` held-out mixtures, matched 15-sample manifest):**
  - `SI-SDR = 9.9176 dB` (median `10.7827 dB`, std `3.4712 dB`)
  - `SI-SDRi = 9.9241 dB` (median `10.7879 dB`, std `3.4724 dB`)
  - `SDR = 10.5205 dB` (median `11.3006 dB`)
  - `SDRi = 10.4058 dB` (median `11.1556 dB`)
  - `≥ 10 dB SI-SDR = 62.80%` (`628 / 1,000`)
  - `peak_infer_vram_mib = 875.7 MiB`
- **Inference Speed Note:** `24.606 ms/utt` (`RTF = 0.004137`, `241.75× realtime`, `5,948.4 s` audio in `24.606 s`) measured on **`AMD Instinct MI300X VF`** (ROCm 7.1, `cudnn.enabled=False`, `OMP/OPENBLAS/MKL/NUMEXPR=1`).

## GitHub Release Assets (`v1.0-dnu2mix-8s-4k-sepformer`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `sepformer_dnu2mix_8s_4k_best.pt` | `318,963,933` bytes (`~304.2 MiB`) | `dd1b9c19a3b50648474fa248b7aa0a4c1bae5a6a3a64fa5186c9b39440e540ad` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-sepformer/sepformer_dnu2mix_8s_4k_best.pt |
| `sepformer_dnu2mix_8s_4k_audio_samples.tar.gz` | `5,724,924` bytes (`~5.5 MiB`) | `652738ba4756df9b2a18e6e45042a9b1dfec8c0e98cccc9d11ce7e256790d08e` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-sepformer/sepformer_dnu2mix_8s_4k_audio_samples.tar.gz |
