# Mamba-TasNet Size S (`0.5/0.5`) — `DNU-2Mix-4s-13.9k` Checkpoint

- **Release:** [`v1.0-dnu2mix-4s-13k9-mamba-s`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-4s-13k9-mamba-s)
- **Dataset:** `DNU-2Mix-4s-13.9k` (`13,900 / 3,000 / 3,000`, fixed `4.000s` = `32,000` samples @ `8 kHz`, max-RMS window crop, `mix_clean`, `speaker_disjoint_verified: true`)
- **Architecture:** Unmodified Mamba-TasNet Size S (`0.5/0.5`, `7,926,528` params)
- **Training:** `200 / 200` epochs (`eff_bs = 16`, `bf16`, `eval_every = 1`, `seed = 1234`, `step = 173,800`, `nonfinite = 0`, lab `2× A30`)
- **Best Validation:** Epoch **`059`** — `SI-SDR = 9.5133 dB`, `SI-SDRi = 9.5165 dB`
- **FP32 Test (`N = 3,000`, `12,000.0 s`):**
  - `SI-SDR`: **`7.5597 dB`** (median `8.5678`, std `4.1018`)
  - `SI-SDRi`: **`7.5622 dB`** (median `8.6023`, std `4.1047`)
  - `SDR`: **`8.5490 dB`** (median `9.5560`)
  - `SDRi`: **`8.3765 dB`** (median `9.4028`)
  - `>= 10 dB`: **`965 / 3,000` (`32.17%`)**
  - Latency / RTF (`shared A30*`): `58.577 ms/utt`, `68.29×` realtime, `392.9 MiB` peak VRAM

## Assets & SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `mambatasnet_s_dnu2mix_4s_13k9_best.pt` | `95486850` | `f1ea2b5387e1c05e02205e2abef87eb095a5132fa2175fe4e4c0dcf708ae7766` |
| `mambatasnet_s_dnu2mix_4s_13k9_audio_samples.tar.gz` | `4321965` | `39e989d189bb043c39c3a1e44b8969c7f0cbc5fddb403848ceae052b8af9d134` |
