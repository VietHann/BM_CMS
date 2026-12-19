#!/usr/bin/env python3
"""
Step 1 of DNU-2Mix generation (adapted from LibriMix create_librispeech_metadata.py):
- Reads raw DNU-ViSpeech metadata ({train,validation,test}/metadata.csv)
- Enforces 100% speaker & checksum disjointness across splits
- Filters utterances outside [min_seconds, max_seconds] (default 3.0s..10.0s) or silent/non-finite loudness
- Sorts each split ascending by sample length and writes <dnu_raw_dir>/metadata/{train,dev,test}.csv
"""

import argparse
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

MIN_SECONDS = 3.0
MAX_SECONDS = 10.0
RATE = 16000


def _inspect_file(task):
    src_path, spk_id, sex, subset, rel_path, expected_sr, min_seconds, max_seconds = task
    audio, sr = sf.read(src_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != RATE:
        # Ensure length equivalence in 16 kHz frames for duration filtering
        eff_len = int(round(len(audio) * (RATE / float(sr))))
    else:
        eff_len = len(audio)
    if len(audio) < int(round(min_seconds * sr)):
        return None
    if max_seconds > 0 and len(audio) > int(round(max_seconds * sr)):
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        meter = pyln.Meter(sr)
        lufs = float(meter.integrated_loudness(audio))
    if not np.isfinite(lufs):
        return None

    return {
        "speaker_ID": spk_id,
        "sex": sex,
        "subset": subset,
        "length": int(eff_len),
        "origin_path": rel_path,
        "orig_sr": int(sr),
        "orig_lufs": round(lufs, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dnu_dir", type=str, required=True, help="Path to raw DNU-ViSpeech directory containing data/{train,validation,test}")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min_seconds", type=float, default=MIN_SECONDS)
    parser.add_argument("--max_seconds", type=float, default=MAX_SECONDS, help="Upper duration bound in seconds (<=0 disables)")
    args = parser.parse_args()

    dnu_dir = Path(args.dnu_dir)
    md_dir = dnu_dir / "metadata"
    md_dir.mkdir(parents=True, exist_ok=True)

    split_map = [("train", "train"), ("validation", "dev"), ("test", "test")]
    speakers_by_split = {}
    checksums_by_split = {}
    rows_by_split = {}

    for raw_sp, out_sp in split_map:
        csv_path = dnu_dir / "data" / raw_sp / "metadata.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing metadata CSV: {csv_path}")
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows_by_split[raw_sp] = rows
        speakers_by_split[raw_sp] = {r["speaker_id"] for r in rows}
        checksums_by_split[raw_sp] = {r["checksum_sha256"] for r in rows}

    split_names = [s for s, _ in split_map]
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            spk_ov = speakers_by_split[s1] & speakers_by_split[s2]
            chk_ov = checksums_by_split[s1] & checksums_by_split[s2]
            assert not spk_ov, f"Speaker leakage between {s1} and {s2}: {spk_ov}"
            assert not chk_ov, f"Checksum leakage between {s1} and {s2}: {len(chk_ov)}"
    print("Verified 100% speaker & checksum disjointness across train/validation/test.")

    for raw_sp, out_sp in split_map:
        tasks = []
        for r in rows_by_split[raw_sp]:
            rel = str(Path("data") / raw_sp / r["file_name"])
            src = dnu_dir / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing audio file: {src}")
            sex = r.get("sex") or r.get("gender") or "U"
            tasks.append((str(src), r["speaker_id"], sex, out_sp, rel, int(r["sample_rate"]), float(args.min_seconds), float(args.max_seconds)))

        kept = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_inspect_file, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Metadata {raw_sp} -> {out_sp}"):
                res = fut.result()
                if res is not None:
                    kept.append(res)

        df = pd.DataFrame(kept)
        df = df.sort_values(["length", "origin_path"], ascending=[True, True]).reset_index(drop=True)
        out_csv = md_dir / f"{out_sp}.csv"
        df.to_csv(out_csv, index=False)
        max_desc = f"{args.max_seconds:g}s" if args.max_seconds > 0 else "inf"
        print(
            f"Saved {out_csv}: {len(df)}/{len(tasks)} utterances kept ({args.min_seconds:g}s <= dur <= {max_desc}, finite LUFS), "
            f"min_len={df['length'].min()}, max_len={df['length'].max()}"
        )


if __name__ == "__main__":
    main()
