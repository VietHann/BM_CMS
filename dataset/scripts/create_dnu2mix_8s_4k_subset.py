#!/usr/bin/env python3
"""Create an isolated DNU-2Mix-8s-4k subset (4,000 train / 1,000 dev / 1,000 test)
by prefix-slicing the seed=72-shuffled DNU-2Mix-8s-13.9k metadata and hardlinking WAVs.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple


SPLIT_SPECS = [
    ("train", "dnu2mix_tr.csv", "dnu2mix_tr_meta.csv", "metrics_train_mix_clean.csv", "mixture_train_mix_clean.csv", "train_n"),
    ("dev", "dnu2mix_cv.csv", "dnu2mix_cv_meta.csv", "metrics_dev_mix_clean.csv", "mixture_dev_mix_clean.csv", "dev_n"),
    ("test", "dnu2mix_tt.csv", "dnu2mix_tt_meta.csv", "metrics_test_mix_clean.csv", "mixture_test_mix_clean.csv", "test_n"),
]

EXPECTED_SPEAKER_COUNTS = {
    "train": 17,
    "dev": 3,
    "test": 4,
}


def read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv_rows(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def hardlink_idempotent(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing source WAV: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        src_stat = src.stat()
        dst_stat = dst.stat()
        if src_stat.st_ino == dst_stat.st_ino and src_stat.st_dev == dst_stat.st_dev:
            return
        raise FileExistsError(f"Destination exists with different inode: {dst}")
    os.link(str(src), str(dst))


def replace_prefix(val: str, src_str: str, dst_str: str) -> str:
    if val.startswith(src_str):
        return dst_str + val[len(src_str):]
    return val.replace(src_str, dst_str)


def parse_pair_key(mixture_id: str) -> Tuple[str, str]:
    parts = mixture_id.split("_")
    if len(parts) < 6:
        raise ValueError(f"Unexpected mixture_ID format: {mixture_id}")
    u1 = f"{parts[0]}_{parts[1]}_{parts[2]}"
    u2 = f"{parts[3]}_{parts[4]}_{parts[5]}"
    return (u1, u2) if u1 <= u2 else (u2, u1)


def median(values: List[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mean_and_std(values: List[float]) -> Tuple[float, float]:
    n = len(values)
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / n
    return mu, math.sqrt(var)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Source DNU-2Mix-8s-13.9k directory")
    parser.add_argument("--dst", required=True, help="Destination DNU-2Mix-8s-4k directory")
    parser.add_argument("--train-n", type=int, default=4000)
    parser.add_argument("--dev-n", type=int, default=1000)
    parser.add_argument("--test-n", type=int, default=1000)
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if src == dst:
        raise ValueError("--src and --dst must differ")

    src_str = str(src)
    dst_str = str(dst)
    src_name = src.name
    src_md = src / "wav8k" / "min" / "metadata"
    dst_md = dst / "wav8k" / "min" / "metadata"
    dst_md.mkdir(parents=True, exist_ok=True)

    counts = {
        "train_n": args.train_n,
        "dev_n": args.dev_n,
        "test_n": args.test_n,
    }

    split_speakers: Dict[str, Set[str]] = {}
    audit_splits: Dict[str, Dict[str, object]] = {}
    total_linked = 0
    written_csvs: List[Path] = []

    for split, sb_name, meta_name, metrics_name, mix_name, count_key in SPLIT_SPECS:
        k = counts[count_key]
        sb_fields, sb_rows_all = read_csv_rows(src_md / sb_name)
        meta_fields, meta_rows_all = read_csv_rows(src_md / meta_name)
        metrics_fields, metrics_rows_all = read_csv_rows(src_md / metrics_name)
        mix_fields, mix_rows_all = read_csv_rows(src_md / mix_name)

        if min(len(sb_rows_all), len(meta_rows_all), len(metrics_rows_all), len(mix_rows_all)) < k:
            raise ValueError(f"Split {split} has fewer than {k} rows")

        sb_rows = sb_rows_all[:k]
        meta_rows = meta_rows_all[:k]
        metrics_rows = metrics_rows_all[:k]
        mix_rows = mix_rows_all[:k]

        out_sb: List[Dict[str, str]] = []
        out_mix: List[Dict[str, str]] = []
        speakers: Set[str] = set()
        pairs: Set[Tuple[str, str]] = set()
        durs: List[float] = []
        snrs: List[float] = []
        max_lin_err = 0.0

        for idx in range(k):
            sb_r = dict(sb_rows[idx])
            meta_r = meta_rows[idx]
            met_r = metrics_rows[idx]
            mix_r = dict(mix_rows[idx])

            sb_stem = Path(sb_r["mix_wav"]).stem
            meta_mid = meta_r["mixture_ID"]
            met_mid = met_r["mixture_ID"]
            mix_mid = mix_r["mixture_ID"]
            if not (sb_stem == meta_mid == met_mid == mix_mid):
                raise AssertionError(
                    f"Row mismatch in {split}[{idx}]: sb={sb_stem} meta={meta_mid} metrics={met_mid} mix={mix_mid}"
                )

            # Hardlink all 3 WAVs (mix_clean, s1, s2)
            for col in ("mix_wav", "s1_wav", "s2_wav"):
                s_wav = Path(sb_r[col])
                d_wav = Path(replace_prefix(sb_r[col], src_str, dst_str))
                hardlink_idempotent(s_wav, d_wav)
                assert d_wav.exists(), f"Missing hardlinked file: {d_wav}"
                sb_r[col] = str(d_wav)
                total_linked += 1

            for col in ("mixture_path", "source_1_path", "source_2_path"):
                mix_r[col] = replace_prefix(mix_r[col], src_str, dst_str)

            out_sb.append(sb_r)
            out_mix.append(mix_r)

            speakers.add(meta_r["s1_spk"])
            speakers.add(meta_r["s2_spk"])
            pairs.add(parse_pair_key(meta_mid))
            durs.append(float(sb_r["duration"]))
            snrs.append(float(meta_r["snr_db"]))
            max_lin_err = max(max_lin_err, float(meta_r["linearity_err_pcm16"]))

        for out_name, fields, rows in (
            (sb_name, sb_fields, out_sb),
            (meta_name, meta_fields, meta_rows),
            (metrics_name, metrics_fields, metrics_rows),
            (mix_name, mix_fields, out_mix),
        ):
            out_p = dst_md / out_name
            write_csv_rows(out_p, fields, rows)
            written_csvs.append(out_p)

        # Verify expected counts and duration bounds
        assert len(out_sb) == k, f"{split}: num_mixtures {len(out_sb)} != {k}"
        assert len(pairs) == k, f"{split}: unique_pairs {len(pairs)} != {k}"
        assert len(speakers) == EXPECTED_SPEAKER_COUNTS[split], (
            f"{split}: num_speakers {len(speakers)} != {EXPECTED_SPEAKER_COUNTS[split]}"
        )
        min_dur = min(durs)
        max_dur = max(durs)
        assert 2.999 <= min_dur and max_dur <= 8.001, (
            f"{split}: duration range [{min_dur}, {max_dur}] out of [3.0, 8.0]"
        )

        snr_mu, snr_sd = mean_and_std(snrs)
        split_speakers[split] = speakers
        audit_splits[split] = {
            "sb_csv": str(dst_md / sb_name),
            "num_mixtures": k,
            "unique_pairs": len(pairs),
            "num_speakers": len(speakers),
            "speakers": sorted(speakers),
            "total_hours": round(sum(durs) / 3600.0, 4),
            "min_dur_s": round(min_dur, 4),
            "median_dur_s": round(median(durs), 4),
            "max_dur_s": round(max_dur, 4),
            "snr_mean_db": round(snr_mu, 4),
            "snr_std_db": round(snr_sd, 4),
            "max_linearity_err_pcm16": max_lin_err,
        }

    # Verify zero stale references to source dataset directory in all output CSVs
    for csv_p in written_csvs:
        text = csv_p.read_text(encoding="utf-8")
        assert src_name not in text, f"Stale reference to {src_name} found in {csv_p}"

    # Verify speaker disjointness across splits
    disjoint = (
        split_speakers["train"].isdisjoint(split_speakers["dev"])
        and split_speakers["train"].isdisjoint(split_speakers["test"])
        and split_speakers["dev"].isdisjoint(split_speakers["test"])
    )
    assert disjoint is True, f"Speaker overlap detected: {split_speakers}"

    audit = {
        "dataset_name": "DNU-2Mix-8s-4k",
        "source_dataset": f"{src_name} (prefix slice)",
        "protocol": "LibriMix exact pairing + pyloudnorm LUFS [-33, -25] + mode=min + resample_poly",
        "n_src": 2,
        "freqs": ["8k"],
        "modes": ["min"],
        "types": ["mix_clean"],
        "splits": audit_splits,
        "speaker_disjoint_verified": disjoint,
    }
    audit_path = dst_md / "dnu2mix_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    expected_wavs = (args.train_n + args.dev_n + args.test_n) * 3
    assert total_linked == expected_wavs, f"total_linked={total_linked} != {expected_wavs}"
    print(f"SUBSET_4K_OK linked_wavs={total_linked} csvs={len(written_csvs)} audit={audit_path}")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
