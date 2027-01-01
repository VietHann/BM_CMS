# SepFormer Vanilla — `DNU-2Mix-4s-13.9k` Checkpoint

- **Release:** [`v1.0-dnu2mix-4s-13k9-sepformer`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-4s-13k9-sepformer)
- **Dataset:** `DNU-2Mix-4s-13.9k` (`13,900 / 3,000 / 3,000`, fixed `4.000s` = `32,000` samples @ `8 kHz`, max-RMS window crop, `mix_clean`, `speaker_disjoint_verified: true`)
- **Architecture:** Unmodified SepFormer (`25,679,361` params)
- **Training:** `200 / 200` epochs (`bf16`, `eval_every = 1`, `seed = 1234`, `step = 334,573`, `nonfinite = 0`; Ep `1–32` MI300X `eff_bs=8`, Ep `33–35` `3× A30` `eff_bs=9`, Ep `36–136` `1× A30` `eff_bs=8`, Ep `137–200` `3× A30` `eff_bs=9`)
- **Best Validation:** Epoch **`093`** — `SI-SDR = 12.0295 dB`, `SI-SDRi = 12.0326 dB`
- **FP32 Test (`N = 3,000`, `12,000.0 s`):**
  - `SI-SDR`: **`9.3858 dB`** (median `9.5183`, std `3.0074`)
  - `SI-SDRi`: **`9.3883 dB`** (median `9.5445`, std `3.0094`)
  - `SDR`: **`10.2891 dB`** (median `10.4307`)
  - `SDRi`: **`10.1165 dB`** (median `10.2672`)
  - `>= 10 dB`: **`1,303 / 3,000` (`43.43%`)**
  - Latency / RTF (dedicated `A30`, GPU `2`): `49.919 ms/utt`, `80.13×` realtime, `560.2 MiB` peak VRAM

## Assets & SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `sepformer_dnu2mix_4s_13k9_best.pt` | `318964765` | `1d0c5292ab9dce616713cbf06f1148b2c425f48a3e46791599df971e75350683` |
| `sepformer_dnu2mix_4s_13k9_audio_samples.tar.gz` | `4320126` | `6c37a2334938fdaf23d1fd58e9db2b236e738ea2d98dc60430afaa8fd92a35ab` |
