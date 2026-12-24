# Mamba-TasNet Size S (`0.5 / 0.5`, `DNU-2Mix-8s-4k`) — Checkpoint & Audio Samples

- **Dataset:** `DNU-2Mix-8s-4k` (`4,000` train / `1,000` dev / `1,000` test, `3.0s–8.0s`, `8 kHz`, `mode=min`, `mix_clean`, prefix slice from `DNU-2Mix-8s-13.9k`, speaker-disjoint `17 / 3 / 4`, unique pairs verified)
- **Architecture:** Unmodified bidirectional Mamba-TasNet Size S (`7,926,528` parameters; `N=256, L=16, stride=8, n_mamba=16, d_state=16, expand=2, conv=4, rms_norm=true, 0.5/0.5 fwd/bwd`)
- **Training:** `200` epochs, full utterance length (`random_crop_train: false`, `limit_training_signal_len: false`), `bf16`, `2× NVIDIA A30` (GPUs `0,1`), `per_gpu_bs=4, grad_accum=2` (`eff_bs=16`), `eval_every_epochs=1`, `nonfinite=0`
- **Best Checkpoint:** Epoch `124 / 200` (`best valid SI-SDR = 7.8453 dB`, `valid SI-SDRi = 7.8471 dB`)
- **FP32 Test Set (`1,000` held-out mixtures, matched 15-sample manifest):**
  - `SI-SDR = 8.2357 dB` (median `8.9088 dB`, std `2.9580 dB`)
  - `SI-SDRi = 8.2422 dB` (median `8.9362 dB`, std `2.9540 dB`)
  - `SDR = 8.8124 dB` (median `9.4004 dB`)
  - `SDRi = 8.6977 dB` (median `9.3106 dB`)
  - `≥ 10 dB SI-SDR = 27.30%` (`273 / 1,000`)
  - `peak_infer_vram_mib = 395.4 MiB`
- **Inference Speed Note:** `61.381 ms/utt` (`RTF = 0.010319`, `96.91× realtime`, `5,948.4 s` audio in `61.381 s`) measured on a **shared lab NVIDIA A30** (`OMP/OPENBLAS/MKL/NUMEXPR=1`).

## GitHub Release Assets (`v1.0-dnu2mix-8s-4k-mamba-s`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `mambatasnet_s_dnu2mix_8s_4k_best.pt` | `95,500,674` bytes (`~91.1 MiB`) | `8a23caae7359a08c1b4f5705d1e9103e4b794b1865a47f6ff928094f8b390861` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-mamba-s/mambatasnet_s_dnu2mix_8s_4k_best.pt |
| `mambatasnet_s_dnu2mix_8s_4k_audio_samples.tar.gz` | `5,725,915` bytes (`~5.5 MiB`) | `484cd10b9e5bf2de870bc048d0ea1bd443bd5de41298ab49baa0180d16ec5a58` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-mamba-s/mambatasnet_s_dnu2mix_8s_4k_audio_samples.tar.gz |
