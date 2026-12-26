# Conv-TasNet Vanilla — `DNU-2Mix-8s-13.9k` Checkpoint

- **Release:** [`v1.0-dnu2mix-8s-13k9-convtasnet`](https://github.com/VietHann/BM_CMS/releases/tag/v1.0-dnu2mix-8s-13k9-convtasnet)
- **Dataset:** `DNU-2Mix-8s-13.9k` (`13,900 / 3,000 / 3,000`, `3.0s–8.0s`, `8 kHz`, `min`, `mix_clean`, `speaker_disjoint_verified: true`)
- **Architecture:** Unmodified Conv-TasNet (`3,475,121` params)
- **Training:** `200 / 200` epochs (`eff_bs = 24`, `bf16`, `seed = 1234`, `step = 115,800`, `nonfinite = 0`; Ep `1–79` `eval_every=5` on lab `3× A30`, Ep `80–200` `eval_every=1` on `MI300X` with `torch.compile(dynamic=True)`)
- **Best Validation:** Epoch **`141`** — `SI-SDR = 8.4085 dB`, `SI-SDRi = 8.4104 dB`
- **FP32 Test (`N = 3,000`, 15/15 matched audio manifest with SepFormer):**
  - `SI-SDR`: **`9.6441 dB`** (median `10.1569`, std `2.9810`)
  - `SI-SDRi`: **`9.6472 dB`** (median `10.1594`, std `2.9768`)
  - `SDR`: **`10.2143 dB`** (median `10.6762`)
  - `SDRi`: **`10.0955 dB`** (median `10.5555`)
  - `>= 10 dB`: **`1,593 / 3,000` (`53.10%`)**
  - Latency / RTF (`MI300X`): `5.434 ms/utt`, `1,092.05×` realtime, `370.9 MiB` peak VRAM

## Assets & SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `convtasnet_dnu2mix_8s_13k9_best.pt` | `41849611` | `63ed498690235c5ac3ddc5fe2055f90e67d66643a6478074049b0827fa78ba1e` |
| `convtasnet_dnu2mix_8s_13k9_audio_samples.tar.gz` | `6278198` | `d965c0e11f1d2ec81fa0e64f6a9ec67e2c15ad7d289104830f490e4db5c28949` |
