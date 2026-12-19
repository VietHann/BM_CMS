# SepFormer Vanilla (`DNU-2Mix 3.0s–10.0s`) — Checkpoint & Audio Samples

- **Architecture:** Unmodified vanilla SepFormer (`25,679,361` parameters; SpeechBrain Encoder + Dual-Path Transformer Intra/Inter blocks, 2 dual-path layers × 8 intra + 8 inter Transformer layers, fast SDPA + Decoder)
- **Best Checkpoint:** Epoch `155 / 200` (`best valid SI-SDR = 12.0697 dB`, `valid SI-SDRi = 12.0678 dB`)
- **FP32 Test Set (`3,000` held-out mixtures):** `SI-SDR = 10.8395 dB` (median `11.8671 dB`), `SI-SDRi = 10.8382 dB`, `SDR = 11.6184 dB`, `SDRi = 11.5063 dB`, `RTF = 0.004583` (`218.20x realtime`)

## GitHub Release Assets (`v1.0-dnu2mix-3-10s-sepformer`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `sepformer_dnu2mix_3_10s_best.pt` | `318,969,117` bytes (`~304.2 MiB`) | `adc18ed992c444af77f0171a3435c1456c4448f4c855665bad614ecd22e9df03` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-sepformer/sepformer_dnu2mix_3_10s_best.pt |
| `sepformer_dnu2mix_3_10s_audio_samples.tar.gz` | `6,395,990` bytes (`~6.1 MiB`) | `8e2ded44cd7fb889f227ef99fa5a769d823731d8f4bba3fb77f66685983949c8` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-sepformer/sepformer_dnu2mix_3_10s_audio_samples.tar.gz |
