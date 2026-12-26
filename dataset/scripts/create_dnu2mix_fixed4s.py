#!/usr/bin/env python3
"""
Build DNU-2Mix-4s-13.9k: fixed 4.000s (32,000 samples @ 8 kHz) 2-speaker mixtures.
- Strictly reads from existing speaker-disjoint splits in dnu_raw/metadata/{train,dev,test}.csv.
- Drops unusable ("lởm") utterances: duration < 4.0s, NaN/Inf, heavy clipping (>1% >= 0.999),
  silent/very-quiet cropped windows (RMS < 1e-4 or LUFS < -50 dB or non-finite LUFS).
- Crops each valid utterance to EXACTLY 4.000s (32,000 samples @ 8 kHz) using the
  highest-energy (max-RMS) 4.0s sliding window (0.25s step) to avoid leading/trailing silence.
- Pairs exact unique cross-speaker pairs: train=13,900, dev=3,000, test=3,000 (seed=72).
- Normalizes loudness per cropped 4.0s source to LUFS ~ U[-33, -25] (LibriMix protocol),
  mixes mix_clean = s1 + s2 with joint headroom scaling, writes PCM16 WAVs.
- Emits SpeechBrain CSVs, meta CSVs, and dnu2mix_audit.json.
"""

import argparse
import csv
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 8000
TARGET_SEC = 4.0
TARGET_LEN = int(round(TARGET_SR * TARGET_SEC))  # 32000
STEP_LEN = 2000  # 0.25s @ 8 kHz
MIN_RMS = 1e-4
MIN_LUFS = -50.0
MAX_CLIP_RATIO = 0.01
CLIP_THRESH = 0.999
MAX_AMP_SAFE = 0.99
LUFS_MIN = -33.0
LUFS_MAX = -25.0


def _best_rms_window(wav: np.ndarray, win: int = TARGET_LEN, step: int = STEP_LEN) -> tuple[np.ndarray, int]:
    """Return the contiguous window of length `win` with maximum RMS energy."""
    n = wav.shape[0]
    if n == win:
        return wav, 0
    # Prefix sum of squares for O(n) exact energy computation
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(np.square(wav, dtype=np.float64), out=cs[1:])
    starts = np.arange(0, n - win + 1, step, dtype=np.int64)
    if starts[-1] != n - win:
        starts = np.append(starts, n - win)
    energies = cs[starts + win] - cs[starts]
    best_start = int(starts[int(np.argmax(energies))])
    return wav[best_start : best_start + win], best_start


def _load_crop_filter_one(args):
    row, dnu_dir = args
    rel = row["origin_path"]
    spk = row["speaker_ID"]
    fp = os.path.join(dnu_dir, rel)
    if not os.path.exists(fp):
        return None, "missing_file"
    try:
        audio, sr = sf.read(fp, dtype="float32", always_2d=False)
    except Exception:
        return None, "read_error"
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        return None, "non_finite"
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, int(sr) // g).astype(np.float32, copy=False)
    if audio.shape[0] < TARGET_LEN:
        return None, "too_short_lt_4s"
    if float(np.mean(np.abs(audio) >= CLIP_THRESH)) > MAX_CLIP_RATIO:
        return None, "heavy_clipping"
    cropped, best_start = _best_rms_window(audio, TARGET_LEN, STEP_LEN)
    rms = float(np.sqrt(np.mean(np.square(cropped, dtype=np.float64))))
    if not math.isfinite(rms) or rms < MIN_RMS:
        return None, "low_rms_silent"
    try:
        meter = pyln.Meter(TARGET_SR)
        lufs = float(meter.integrated_loudness(cropped))
    except Exception:
        return None, "lufs_error"
    if not math.isfinite(lufs) or lufs < MIN_LUFS:
        return None, "low_or_nonfinite_lufs"
    utt_id = Path(rel).stem
    return {
        "utt_id": utt_id,
        "speaker_ID": spk,
        "origin_path": rel,
        "crop_start_s": round(best_start / TARGET_SR, 4),
        "orig_dur_s": round(audio.shape[0] / TARGET_SR, 4),
        "lufs": lufs,
        "rms": rms,
        "audio": cropped,
    }, "kept"


def _sample_unique_pairs(items: list[dict], target_n: int, rng: random.Random) -> list[tuple[int, int, float, float]]:
    """Sample `target_n` unique unordered cross-speaker pairs + LibriMix target LUFS."""
    by_spk: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_spk.setdefault(it["speaker_ID"], []).append(idx)
    spks = sorted(by_spk.keys())
    if len(spks) < 2:
        raise RuntimeError(f"Need >= 2 speakers, got {len(spks)}")
    seen = set()
    pairs = []
    max_attempts = target_n * 50
    attempts = 0
    while len(pairs) < target_n and attempts < max_attempts:
        attempts += 1
        s1_spk, s2_spk = rng.sample(spks, 2)
        i1 = rng.choice(by_spk[s1_spk])
        i2 = rng.choice(by_spk[s2_spk])
        key = (min(i1, i2), max(i1, i2))
        if key in seen:
            continue
        seen.add(key)
        t1 = rng.uniform(LUFS_MIN, LUFS_MAX)
        t2 = rng.uniform(LUFS_MIN, LUFS_MAX)
        pairs.append((i1, i2, t1, t2))
    if len(pairs) < target_n:
        raise RuntimeError(f"Only generated {len(pairs)} / {target_n} unique pairs after {attempts} attempts")
    return pairs


def _write_pair(args):
    idx_id, it1, it2, t1_lufs, t2_lufs, split_out = args
    g1 = 10.0 ** ((t1_lufs - it1["lufs"]) / 20.0)
    g2 = 10.0 ** ((t2_lufs - it2["lufs"]) / 20.0)
    s1 = it1["audio"] * np.float32(g1)
    s2 = it2["audio"] * np.float32(g2)
    mix = s1 + s2

    max_amp = max(float(np.max(np.abs(mix))), float(np.max(np.abs(s1))), float(np.max(np.abs(s2))))
    if max_amp > MAX_AMP_SAFE:
        scale = np.float32(MAX_AMP_SAFE / max_amp)
        s1 = s1 * scale
        s2 = s2 * scale
        mix = mix * scale

    e1 = float(np.sum(np.square(s1, dtype=np.float64)))
    e2 = float(np.sum(np.square(s2, dtype=np.float64)))
    snr_db = 10.0 * math.log10((e1 + 1e-12) / (e2 + 1e-12))

    # Quantize to PCM16 and measure linearity error
    q_s1 = np.clip(np.round(s1 * 32767.0), -32768, 32767).astype(np.int16)
    q_s2 = np.clip(np.round(s2 * 32767.0), -32768, 32767).astype(np.int16)
    q_mix = np.clip(np.round(mix * 32767.0), -32768, 32767).astype(np.int16)
    lin_err = float(np.max(np.abs((q_mix.astype(np.float32) - (q_s1.astype(np.float32) + q_s2.astype(np.float32))) / 32767.0)))

    mix_id = f"{it1['speaker_ID']}_{it1['utt_id']}_{it2['speaker_ID']}_{it2['utt_id']}"
    fn = f"{mix_id}.wav"
    p_mix = os.path.join(split_out, "mix_clean", fn)
    p_s1 = os.path.join(split_out, "s1", fn)
    p_s2 = os.path.join(split_out, "s2", fn)
    sf.write(p_mix, q_mix, TARGET_SR, subtype="PCM_16")
    sf.write(p_s1, q_s1, TARGET_SR, subtype="PCM_16")
    sf.write(p_s2, q_s2, TARGET_SR, subtype="PCM_16")

    return (
        {
            "ID": f"{idx_id:05d}",
            "duration": f"{TARGET_SEC:.4f}",
            "mix_wav": p_mix,
            "mix_wav_format": "wav",
            "mix_wav_opts": "",
            "s1_wav": p_s1,
            "s1_wav_format": "wav",
            "s1_wav_opts": "",
            "s2_wav": p_s2,
            "s2_wav_format": "wav",
            "s2_wav_opts": "",
        },
        {
            "ID": f"{idx_id:05d}",
            "mixture_ID": mix_id,
            "s1_spk": it1["speaker_ID"],
            "s2_spk": it2["speaker_ID"],
            "snr_db": round(snr_db, 4),
            "duration_s": round(TARGET_SEC, 4),
            "length": TARGET_LEN,
            "linearity_err_pcm16": round(lin_err, 6),
        },
    )


def process_split(split_name: str, sb_tag: str, meta_csv: str, target_n: int, dnu_dir: str, out_dir: str, workers: int, seed: int):
    print(f"\n=== [{split_name}] Loading & filtering from {meta_csv} ===", flush=True)
    with open(meta_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    reject_counts: dict[str, int] = {}
    kept: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res, reason in ex.map(_load_crop_filter_one, [(r, dnu_dir) for r in rows], chunksize=64):
            if reason == "kept":
                kept.append(res)
            else:
                reject_counts[reason] = reject_counts.get(reason, 0) + 1
    kept.sort(key=lambda x: (x["speaker_ID"], x["utt_id"]))
    spks = sorted({it["speaker_ID"] for it in kept})
    print(f"  input={len(rows)} | kept={len(kept)} ({len(spks)} spk) | rejected={reject_counts}", flush=True)

    rng = random.Random(seed)
    pairs = _sample_unique_pairs(kept, target_n, rng)
    split_out = os.path.join(out_dir, "wav8k", "min", split_name)
    for sub in ("mix_clean", "s1", "s2"):
        os.makedirs(os.path.join(split_out, sub), exist_ok=True)
    md_out = os.path.join(out_dir, "wav8k", "min", "metadata")
    os.makedirs(md_out, exist_ok=True)

    sb_rows, meta_rows = [], []
    # Write synchronously or in thread pool (avoid pickling large RAM arrays across processes!)
    for idx_id, (i1, i2, t1, t2) in enumerate(pairs):
        sr_row, mr_row = _write_pair((idx_id, kept[i1], kept[i2], t1, t2, split_out))
        sb_rows.append(sr_row)
        meta_rows.append(mr_row)
        if (idx_id + 1) % 2500 == 0 or (idx_id + 1) == target_n:
            print(f"  wrote {idx_id + 1}/{target_n} mixtures", flush=True)

    sb_csv = os.path.join(md_out, f"dnu2mix_{sb_tag}.csv")
    with open(sb_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sb_rows[0].keys()))
        w.writeheader()
        w.writerows(sb_rows)

    meta_out_csv = os.path.join(md_out, f"dnu2mix_{sb_tag}_meta.csv")
    with open(meta_out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader()
        w.writerows(meta_rows)

    snrs = np.array([r["snr_db"] for r in meta_rows], dtype=np.float64)
    max_err = max(r["linearity_err_pcm16"] for r in meta_rows)
    return {
        "sb_csv": sb_csv,
        "num_mixtures": len(meta_rows),
        "unique_pairs": len({r["mixture_ID"] for r in meta_rows}),
        "num_speakers": len(spks),
        "speakers": spks,
        "source_utts_input": len(rows),
        "source_utts_kept": len(kept),
        "source_utts_rejected": reject_counts,
        "total_hours": round(len(meta_rows) * TARGET_SEC / 3600.0, 4),
        "min_dur_s": TARGET_SEC,
        "median_dur_s": TARGET_SEC,
        "max_dur_s": TARGET_SEC,
        "fixed_samples_8k": TARGET_LEN,
        "snr_mean_db": round(float(snrs.mean()), 4),
        "snr_std_db": round(float(snrs.std()), 4),
        "max_linearity_err_pcm16": round(float(max_err), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dnu_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--train_mixtures", type=int, default=13900)
    ap.add_argument("--dev_mixtures", type=int, default=3000)
    ap.add_argument("--test_mixtures", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=72)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    md_in = os.path.join(args.dnu_dir, "metadata")
    splits = {}
    splits["train"] = process_split("train", "tr", os.path.join(md_in, "train.csv"), args.train_mixtures, args.dnu_dir, args.out_dir, args.workers, args.seed)
    splits["dev"] = process_split("dev", "cv", os.path.join(md_in, "dev.csv"), args.dev_mixtures, args.dnu_dir, args.out_dir, args.workers, args.seed + 1)
    splits["test"] = process_split("test", "tt", os.path.join(md_in, "test.csv"), args.test_mixtures, args.dnu_dir, args.out_dir, args.workers, args.seed + 2)

    s_tr, s_cv, s_tt = set(splits["train"]["speakers"]), set(splits["dev"]["speakers"]), set(splits["test"]["speakers"])
    disjoint = len(s_tr & s_cv) == 0 and len(s_tr & s_tt) == 0 and len(s_cv & s_tt) == 0
    assert disjoint, f"Speaker overlap detected! tr&cv={s_tr&s_cv}, tr&tt={s_tr&s_tt}, cv&tt={s_cv&s_tt}"

    audit = {
        "dataset_name": "DNU-2Mix-4s-13.9k",
        "source_dataset": "dnu_raw (DNU-ViSpeech train/dev/test speaker-disjoint splits)",
        "crop_policy": "fixed 4.000s (32,000 samples @ 8 kHz), max-RMS sliding window (step=0.25s)",
        "quality_filters": {
            "min_duration_s": TARGET_SEC,
            "min_rms": MIN_RMS,
            "min_lufs_db": MIN_LUFS,
            "max_clip_ratio_at_0.999": MAX_CLIP_RATIO,
            "require_finite": True,
        },
        "protocol": "LibriMix exact pairing + pyloudnorm LUFS [-33, -25] on cropped 4s + mix_clean=s1+s2 + resample_poly",
        "n_src": 2,
        "freqs": ["8k"],
        "modes": ["min"],
        "types": ["mix_clean"],
        "seed": args.seed,
        "splits": splits,
        "speaker_disjoint_verified": disjoint,
    }
    audit_path = os.path.join(args.out_dir, "wav8k", "min", "metadata", "dnu2mix_audit.json")
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)
    print("\n=== AUDIT SAVED ===", audit_path)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "speakers"} for k, v in splits.items()}, indent=2))
    print("speaker_disjoint_verified =", disjoint)


if __name__ == "__main__":
    main()
