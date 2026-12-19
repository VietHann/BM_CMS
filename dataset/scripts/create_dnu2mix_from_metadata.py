#!/usr/bin/env python3
"""
Step 3 of DNU-2Mix generation (adapted from LibriMix create_librimix_from_metadata.py):
- Reads dnu2mix_{train,dev,test}.csv & _info.csv
- Applies precomputed LUFS gains at 16 kHz, resamples to 8 kHz via resample_poly,
  truncates to mode=min, writes PCM_16 WAVs into <out_dir>/wav8k/min/<split>/{s1,s2,mix_clean}/
- Writes LibriMix-standard mixture_*_mix_clean.csv & metrics_*_mix_clean.csv,
  SpeechBrain-compatible dnu2mix_{tr,cv,tt}.csv & _meta.csv, and dnu2mix_audit.json.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

EPS = 1e-10
RATE = 16000


def snr_xy(x: np.ndarray, y: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(x ** 2) / (np.mean(y ** 2) + EPS) + EPS))


def fit_lengths(source_list, mode: str):
    if mode == "min":
        target_length = min(len(s) for s in source_list)
        return [s[:target_length] for s in source_list]
    target_length = max(len(s) for s in source_list)
    return [np.pad(s, (0, target_length - len(s)), mode="constant") for s in source_list]


def _process_row_worker(task):
    (
        idx,
        row_dict,
        info_dict,
        dnu_dir_str,
        split_dir_str,
        freq_hz,
        mode,
        n_src,
    ) = task
    dnu_dir = Path(dnu_dir_str)
    split_dir = Path(split_dir_str)
    mix_id = str(row_dict["mixture_ID"])

    sources_resampled = []
    for i in range(n_src):
        rel_path = row_dict[f"source_{i + 1}_path"]
        gain = float(row_dict[f"source_{i + 1}_gain"])
        s, sr = sf.read(str(dnu_dir / rel_path), dtype="float32")
        if s.ndim > 1:
            s = np.mean(s, axis=1)
        s_scaled = (s * gain).astype(np.float64)
        if sr != freq_hz:
            gcd = int(np.gcd(sr, freq_hz))
            s_res = resample_poly(s_scaled, freq_hz // gcd, sr // gcd).astype(np.float32)
        else:
            s_res = s_scaled.astype(np.float32)
        sources_resampled.append(s_res)

    reshaped = fit_lengths(sources_resampled, mode=mode)
    mixture = np.zeros_like(reshaped[0], dtype=np.float32)
    for src in reshaped:
        mixture += src

    # Guard against rare resampling overshoot >= 1.0 before PCM_16 quantization
    max_amp = max(float(np.max(np.abs(mixture))), *(float(np.max(np.abs(s))) for s in reshaped))
    if max_amp > 0.999:
        scale = 0.999 / max_amp
        mixture = (mixture * scale).astype(np.float32)
        reshaped = [(s * scale).astype(np.float32) for s in reshaped]
        max_amp = 0.999

    fname = f"{mix_id}.wav"
    abs_sources = []
    for i in range(n_src):
        p = (split_dir / f"s{i + 1}" / fname).resolve()
        sf.write(str(p), reshaped[i], freq_hz, subtype="PCM_16")
        abs_sources.append(str(p))

    abs_mix = str((split_dir / "mix_clean" / fname).resolve())
    sf.write(abs_mix, mixture, freq_hz, subtype="PCM_16")

    # Verify PCM16 additivity and RMS directly from saved WAVs
    q_mix, _ = sf.read(abs_mix, dtype="float32")
    q_srcs = [sf.read(p, dtype="float32")[0] for p in abs_sources]
    lin_err = float(np.max(np.abs(q_mix - sum(q_srcs))))
    min_rms = min(float(np.sqrt(np.mean(qs ** 2) + 1e-12)) for qs in q_srcs)

    snr_list = [snr_xy(reshaped[i], mixture - reshaped[i]) for i in range(n_src)]
    snr_s1_vs_s2 = snr_xy(reshaped[0], reshaped[1])
    length = len(mixture)
    dur_s = length / float(freq_hz)

    return {
        "idx": idx,
        "mixture_ID": mix_id,
        "mix_path": abs_mix,
        "src_paths": abs_sources,
        "length": int(length),
        "duration_s": round(dur_s, 4),
        "snr_list": [round(v, 4) for v in snr_list],
        "snr_s1_vs_s2": round(snr_s1_vs_s2, 4),
        "s1_spk": str(info_dict["speaker_1_ID"]),
        "s2_spk": str(info_dict["speaker_2_ID"]),
        "lin_err": lin_err,
        "max_amp": max_amp,
        "min_rms": min_rms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dnu_dir", type=str, required=True)
    parser.add_argument("--metadata_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True, help="Output root, e.g. /content/data/DNU-2Mix")
    parser.add_argument("--n_src", type=int, default=2)
    parser.add_argument("--freqs", nargs="+", default=["8k"])
    parser.add_argument("--modes", nargs="+", default=["min"])
    parser.add_argument("--types", nargs="+", default=["mix_clean"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    dnu_dir = Path(args.dnu_dir)
    md_dir = Path(args.metadata_dir)
    out_root = Path(args.out_dir)

    sb_map = {"train": "tr", "dev": "cv", "test": "tt"}
    audit = {
        "dataset_name": "DNU-2Mix",
        "protocol": "LibriMix exact pairing + pyloudnorm LUFS [-33, -25] + mode=min + resample_poly",
        "n_src": args.n_src,
        "freqs": args.freqs,
        "modes": args.modes,
        "types": args.types,
        "splits": {},
        "speaker_disjoint_verified": True,
    }
    spks_by_split = {}

    for freq_str in args.freqs:
        freq_hz = int(freq_str.lower().replace("k", "")) * 1000
        for mode in args.modes:
            mode_dir = out_root / f"wav{freq_str.lower()}" / mode.lower()
            meta_out_dir = mode_dir / "metadata"
            meta_out_dir.mkdir(parents=True, exist_ok=True)

            for split_name in ["train", "dev", "test"]:
                md_csv = md_dir / f"dnu2mix_{split_name}.csv"
                info_csv = md_dir / f"dnu2mix_{split_name}_info.csv"
                df_md = pd.read_csv(md_csv)
                df_info = pd.read_csv(info_csv)
                assert len(df_md) == len(df_info)

                split_dir = mode_dir / split_name
                for sub in [f"s{i + 1}" for i in range(args.n_src)] + list(args.types):
                    (split_dir / sub).mkdir(parents=True, exist_ok=True)

                tasks = [
                    (
                        i,
                        df_md.iloc[i].to_dict(),
                        df_info.iloc[i].to_dict(),
                        str(dnu_dir),
                        str(split_dir),
                        freq_hz,
                        mode.lower(),
                        args.n_src,
                    )
                    for i in range(len(df_md))
                ]

                results = [None] * len(tasks)
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    futs = [ex.submit(_process_row_worker, t) for t in tasks]
                    for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Audio {freq_str}/{mode}/{split_name}"):
                        r = fut.result()
                        results[r["idx"]] = r

                # LibriMix CSVs
                mix_cols = ["mixture_ID", "mixture_path"] + [f"source_{i + 1}_path" for i in range(args.n_src)] + ["length"]
                met_cols = ["mixture_ID"] + [f"source_{i + 1}_SNR" for i in range(args.n_src)]
                sb_cols = [
                    "ID", "duration",
                    "mix_wav", "mix_wav_format", "mix_wav_opts",
                    "s1_wav", "s1_wav_format", "s1_wav_opts",
                    "s2_wav", "s2_wav_format", "s2_wav_opts",
                ]
                meta_cols = ["ID", "mixture_ID", "s1_spk", "s2_spk", "snr_db", "duration_s", "length", "linearity_err_pcm16"]

                mix_rows, met_rows, sb_rows, ext_meta_rows = [], [], [], []
                split_spks = set()
                for r in results:
                    assert r["s1_spk"] != r["s2_spk"], f"Same-speaker leakage in {r['mixture_ID']}"
                    split_spks.update([r["s1_spk"], r["s2_spk"]])
                    mix_rows.append([r["mixture_ID"], r["mix_path"], *r["src_paths"], r["length"]])
                    met_rows.append([r["mixture_ID"], *r["snr_list"]])
                    sb_rows.append({
                        "ID": f"{r['idx']:05d}",
                        "duration": r["duration_s"],
                        "mix_wav": r["mix_path"],
                        "mix_wav_format": "wav",
                        "mix_wav_opts": "",
                        "s1_wav": r["src_paths"][0],
                        "s1_wav_format": "wav",
                        "s1_wav_opts": "",
                        "s2_wav": r["src_paths"][1],
                        "s2_wav_format": "wav",
                        "s2_wav_opts": "",
                    })
                    ext_meta_rows.append({
                        "ID": f"{r['idx']:05d}",
                        "mixture_ID": r["mixture_ID"],
                        "s1_spk": r["s1_spk"],
                        "s2_spk": r["s2_spk"],
                        "snr_db": r["snr_s1_vs_s2"],
                        "duration_s": r["duration_s"],
                        "length": r["length"],
                        "linearity_err_pcm16": round(r["lin_err"], 6),
                    })

                spks_by_split[split_name] = split_spks
                pd.DataFrame(mix_rows, columns=mix_cols).to_csv(meta_out_dir / f"mixture_{split_name}_mix_clean.csv", index=False)
                pd.DataFrame(met_rows, columns=met_cols).to_csv(meta_out_dir / f"metrics_{split_name}_mix_clean.csv", index=False)

                sb_tag = sb_map[split_name]
                with open(meta_out_dir / f"dnu2mix_{sb_tag}.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=sb_cols)
                    w.writeheader()
                    w.writerows(sb_rows)
                with open(meta_out_dir / f"dnu2mix_{sb_tag}_meta.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=meta_cols)
                    w.writeheader()
                    w.writerows(ext_meta_rows)

                durs = np.array([r["duration_s"] for r in results])
                snrs = np.array([r["snr_s1_vs_s2"] for r in results])
                max_lin = max(r["lin_err"] for r in results)
                max_peak = max(r["max_amp"] for r in results)
                min_rms = min(r["min_rms"] for r in results)
                assert max_lin < 1e-3, f"Linearity check failed: {max_lin}"
                assert float(durs.min()) >= 2.999, f"Duration < 3.0s found: {durs.min()}"

                audit["splits"][split_name] = {
                    "sb_csv": str((meta_out_dir / f"dnu2mix_{sb_tag}.csv").resolve()),
                    "num_mixtures": len(results),
                    "num_speakers": len(split_spks),
                    "speakers": sorted(split_spks),
                    "total_hours": round(float(durs.sum()) / 3600.0, 4),
                    "min_dur_s": round(float(durs.min()), 4),
                    "median_dur_s": round(float(np.median(durs)), 4),
                    "max_dur_s": round(float(durs.max()), 4),
                    "snr_mean_db": round(float(snrs.mean()), 4),
                    "snr_std_db": round(float(snrs.std()), 4),
                    "max_linearity_err_pcm16": round(max_lin, 6),
                    "max_peak_amp": round(max_peak, 6),
                    "min_source_rms": round(min_rms, 6),
                }

            assert not (spks_by_split["train"] & spks_by_split["dev"])
            assert not (spks_by_split["train"] & spks_by_split["test"])
            assert not (spks_by_split["dev"] & spks_by_split["test"])

            audit_path = meta_out_dir / "dnu2mix_audit.json"
            with open(audit_path, "w", encoding="utf-8") as f:
                json.dump(audit, f, indent=2)
            print("=== DNU-2Mix AUDIT SUMMARY ===")
            print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
