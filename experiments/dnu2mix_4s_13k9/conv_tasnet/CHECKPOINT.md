# Conv-TasNet Vanilla — `DNU-2Mix-4s-13.9k` Checkpoint

- **Release:** [`v1.0-dnu2mix-4s-13k9-convtasnet`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-4s-13k9-convtasnet)
- **Dataset:** `DNU-2Mix-4s-13.9k` (`13,900 / 3,000 / 3,000`, fixed `4.000s` = `32,000` samples @ `8 kHz`, max-RMS window crop, `mix_clean`, `speaker_disjoint_verified: true`)
- **Architecture:** Unmodified Conv-TasNet (`3,475,121` params)
- **Training:** `200 / 200` epochs (`eff_bs = 24`, `bf16`, `eval_every = 1`, `seed = 1234`, `step = 115,800`, `nonfinite = 0`, lab `2× A30`)
- **Best Validation:** Epoch **`070`** — `SI-SDR = 8.8371 dB`, `SI-SDRi = 8.8403 dB`
- **FP32 Test (`N = 3,000`, `12,000.0 s`):**
  - `SI-SDR`: **`7.5209 dB`** (median `7.9653`, std `3.1584`)
  - `SI-SDRi`: **`7.5234 dB`** (median `7.9656`, std `3.1599`)
  - `SDR`: **`8.3262 dB`** (median `8.8740`)
  - `SDRi`: **`8.1537 dB`** (median `8.6734`)
  - `>= 10 dB`: **`679 / 3,000` (`22.63%`)**
  - Latency / RTF (`shared A30*`): `18.161 ms/utt`, `220.25×` realtime, `119.1 MiB` peak VRAM

## Assets & SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `convtasnet_dnu2mix_4s_13k9_best.pt` | `41832587` | `1b2691dff4e65368be2752447dcf652f777f27d68d1c24a841b2e8c263e57bd3` |
| `convtasnet_dnu2mix_4s_13k9_audio_samples.tar.gz` | `4319715` | `e1109e5396b537675a6e8c098c9d9fd4906c6a01229b1667ad2973e8bc705b2b` |
