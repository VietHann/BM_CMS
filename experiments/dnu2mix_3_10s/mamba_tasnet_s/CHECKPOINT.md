# Mamba-TasNet Size S (`DNU-2Mix 3.0s–10.0s`) — Checkpoint & Audio Samples

- **Architecture:** Unmodified Mamba-TasNet Size S (`7,926,528` parameters; SpeechBrain Encoder + 16-layer Bidirectional Mamba MaskNet with `0.5/0.5` forward/backward fusion + Decoder)
- **Best Checkpoint:** Epoch `60 / 200` (`best valid SI-SDR = 10.3035 dB`, `valid SI-SDRi = 10.3016 dB`)
- **FP32 Test Set (`3,000` held-out mixtures):** `SI-SDR = 9.1138 dB` (median `10.1038 dB`), `SI-SDRi = 9.1125 dB`, `SDR = 9.8762 dB`, `SDRi = 9.7641 dB`, `RTF = 0.002174` (`459.95x realtime`)

## GitHub Release Assets (`v1.0-dnu2mix-3-10s-mamba-s`)

| Artifact | Size | SHA-256 | Download URL |
| :--- | :---: | :--- | :--- |
| `mambatasnet_s_dnu2mix_3_10s_best.pt` | `95,485,377` bytes (`~91.1 MiB`) | `2787321fbd922df6393a63a2d25378f6df608c341999529d35162bf979f62089` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s/mambatasnet_s_dnu2mix_3_10s_best.pt |
| `mambatasnet_s_dnu2mix_3_10s_audio_samples.tar.gz` | `6,402,636` bytes (`~6.1 MiB`) | `dc987395da0fabb41ad647ef7575d50ea22e7a97e5e96792d15b2424f4b24886` | https://github.com/VietHann/BM_CMS/releases/download/v1.0-dnu2mix-3-10s-mamba-s/mambatasnet_s_dnu2mix_3_10s_audio_samples.tar.gz |
