# SepFormer Vanilla — `DNU-2Mix-8s-13.9k` Checkpoint

- **Release:** [`v1.0-dnu2mix-8s-13k9-sepformer`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-13k9-sepformer)
- **Dataset:** `DNU-2Mix-8s-13.9k` (`13,900 / 3,000 / 3,000`, `3.0s–8.0s`, `8 kHz`, `min`, `mix_clean`, `speaker_disjoint_verified: true`)
- **Architecture:** Unmodified SepFormer (`25,679,361` params)
- **Training:** `200 / 200` epochs (`eff_bs = 8`, `bf16`, `eval_every = 1`, `seed = 1234`, `step = 347,400`, `nonfinite = 0`)
- **Best Validation:** Epoch **`060`** — `SI-SDR = 11.3114 dB`, `SI-SDRi = 11.3133 dB`
- **FP32 Test (`N = 3,000`):**
  - `SI-SDR`: **`11.0827 dB`** (median `11.8301`, std `3.2497`)
  - `SI-SDRi`: **`11.0857 dB`** (median `11.8316`, std `3.2466`)
  - `SDR`: **`11.6462 dB`** (median `12.3431`)
  - `SDRi`: **`11.5273 dB`** (median `12.2133`)
  - `>= 10 dB`: **`2,171 / 3,000` (`72.37%`)**
  - Latency / RTF (`MI300X`): `24.587 ms/utt`, `241.37×` realtime, `883.2 MiB` peak VRAM

## Assets & SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `sepformer_dnu2mix_8s_13k9_best.pt` | `318951901` | `3e42358fb4448d537078be987b47c4222465a32fa7ddf1831151832d762af453` |
| `sepformer_dnu2mix_8s_13k9_audio_samples.tar.gz` | `6261502` | `ffa9254d1bd3da5ac6ab0819f054812b1e44ccc862e9ec2efa50a76bab156568` |
