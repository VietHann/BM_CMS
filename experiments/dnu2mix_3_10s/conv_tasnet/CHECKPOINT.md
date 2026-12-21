# Conv-TasNet (`DNU-2Mix 3.0s–10.0s`) — Checkpoint & Audio Samples

- **Architecture:** Unmodified non-causal Conv-TasNet (`3,475,121` parameters; `N=512, L=16, B=128, H=512, P=3, X=8, R=3, norm=gln, activate=relu`)
- **Best Checkpoint:** Epoch `110 / 200` (`best valid SI-SDR = 9.9964 dB`, `valid SI-SDRi = 9.9945 dB`)
- **FP32 Test Set (`3,000` held-out mixtures, matched 15-sample manifest):** `SI-SDR = 9.1040 dB` (median `9.7232 dB`), `SI-SDRi = 9.1027 dB` (median `9.7317 dB`), `SDR = 9.8024 dB` (median `10.3046 dB`), `SDRi = 9.6903 dB` (median `10.1946 dB`), `45.83% ≥ 10 dB`, `peak VRAM = 203.9 MiB`
- **Inference Speed Note:** `42.84 ms/utt` (`RTF = 0.006599`, `151.53× realtime`) measured on a **shared lab NVIDIA A30** (`OMP/OPENBLAS/MKL=1`); SepFormer and Mamba-S (`0.5/0.5`) were measured on a dedicated **RTX PRO 6000 Blackwell (G4)** and Mamba-S (`α/1−α`) on a dedicated **A100-SXM4-40GB**.

## GitHub Release Assets (`v1.0-dnu2mix-3-10s-convtasnet`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `convtasnet_dnu2mix_3_10s_best.pt` | `41,839,243` bytes (`~39.9 MiB`) | `14a360bab487ed2b81225364a50dcbe4efe256b141f1f7e844076bbb11fb9214` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-convtasnet/convtasnet_dnu2mix_3_10s_best.pt |
| `convtasnet_dnu2mix_3_10s_audio_samples.tar.gz` | `6,446,359` bytes (`~6.1 MiB`) | `c4844ffc68c3d00a9ee254693276b28899ee00ccff1a23fb5871204cc43ed63b` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-convtasnet/convtasnet_dnu2mix_3_10s_audio_samples.tar.gz |
