# Conv-TasNet (`DNU-2Mix-8s-4k`) — Checkpoint & Audio Samples

- **Dataset:** `DNU-2Mix-8s-4k` (`4,000` train / `1,000` dev / `1,000` test, `3.0s–8.0s`, `8 kHz`, `mode=min`, `mix_clean`, prefix slice from `DNU-2Mix-8s-13.9k`, speaker-disjoint `17 / 3 / 4`, unique pairs verified)
- **Architecture:** Unmodified non-causal Conv-TasNet (`3,475,121` parameters; `N=512, L=16, B=128, H=512, P=3, X=8, R=3, norm=gln, activate=relu`)
- **Training:** `200` epochs, full utterance length (`random_crop_train: false`, `limit_training_signal_len: false`), `bf16`, `3× NVIDIA A30`, `per_gpu_bs=4, grad_accum=2` (`eff_bs=24`), `eval_every_epochs=1`, `nonfinite=0`
- **Best Checkpoint:** Epoch `81 / 200` (`best valid SI-SDR = 8.9324 dB`, `valid SI-SDRi = 8.9342 dB`)
- **FP32 Test Set (`1,000` held-out mixtures, canonical 15-sample manifest):**
  - `SI-SDR = 8.5014 dB` (median `8.9481 dB`, std `2.5747 dB`)
  - `SI-SDRi = 8.5079 dB` (median `8.9776 dB`, std `2.5711 dB`)
  - `SDR = 9.0746 dB` (median `9.4683 dB`)
  - `SDRi = 8.9599 dB` (median `9.3520 dB`)
  - `≥ 10 dB SI-SDR = 27.90%` (`279 / 1,000`)
  - `peak_infer_vram_mib = 174.4 MiB`
- **Inference Speed Note:** `23.191 ms/utt` (`RTF = 0.003899`, `256.5× realtime`, `5,948.4 s` audio in `23.191 s`) measured on a **shared lab NVIDIA A30** (`OMP/OPENBLAS/MKL/NUMEXPR=1`).

## GitHub Release Assets (`v1.0-dnu2mix-8s-4k-convtasnet`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `convtasnet_dnu2mix_8s_4k_best.pt` | `41,835,147` bytes (`~39.9 MiB`) | `a76861cf9d6179c7d2641ebc5612059a9cb13c11487314b959a813f1e6908647` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-convtasnet/convtasnet_dnu2mix_8s_4k_best.pt |
| `convtasnet_dnu2mix_8s_4k_audio_samples.tar.gz` | `5,756,196` bytes (`~5.5 MiB`) | `d33a837d39757802da534a9272e44a61922ef07afcf6c32963b5cfcbee9f5fea` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-8s-4k-convtasnet/convtasnet_dnu2mix_8s_4k_audio_samples.tar.gz |
