#!/usr/bin/env python3
"""
Step 2 of DNU-2Mix generation (adapted from LibriMix create_librimix_metadata.py):
- Clean 2-speaker pairing (`random.seed(72)`):
  * train: each utterance used once without replacement, floored to multiple of 100
  * dev & test: 3,000 deduplicated 2-speaker pairs each
- Computes ITU-R BS.1770 integrated loudness (`pyloudnorm`) on speech sources,
  independently targets loudness in [-33, -25] LUFS, prevents clipping above 0.9,
  and stores exact `source_1_gain` / `source_2_gain` in metadata CSVs.
"""

import argparse
import os
import random
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

EPS = 1e-10
MAX_AMP = 0.9
RATE = 16000
MIN_LOUDNESS = -33
MAX_LOUDNESS = -25


def set_utt_pairs(dnu_md_file: pd.DataFrame, n_src: int = 2):
    c = 0
    index = list(range(len(dnu_md_file)))
    pair_list = []
    while len(index) >= n_src and c < 200:
        couple = random.sample(index, n_src)
        speakers = {dnu_md_file.iloc[couple[i]]["speaker_ID"] for i in range(n_src)}
        if len(speakers) != n_src:
            c += 1
        else:
            for i in range(n_src):
                index.remove(couple[i])
            pair_list.append(couple)
            c = 0
    return pair_list


def set_pairs(
    dnu_md_file: pd.DataFrame,
    subset_name: str,
    n_src: int = 2,
    eval_mixtures: int = 3000,
    train_mixtures: Optional[int] = None,
):
    if "train" in subset_name and train_mixtures is None:
        return set_utt_pairs(dnu_md_file, n_src)

    target_n = train_mixtures if "train" in subset_name else eval_mixtures
    seen = set()
    utt_pairs = []
    while len(utt_pairs) < target_n:
        batch = set_utt_pairs(dnu_md_file, n_src)
        if not batch:
            raise RuntimeError(f"Could not form more unique {n_src}-speaker pairs for {subset_name} (got {len(utt_pairs)}/{target_n})")
        for couple in batch:
            key = tuple(sorted(couple))
            if key not in seen:
                seen.add(key)
                utt_pairs.append(couple)
                if len(utt_pairs) >= target_n:
                    break
    return utt_pairs[:target_n]


def read_sources(metadata_file: pd.DataFrame, pair, n_src: int, dnu_dir: Path):
    sources = [metadata_file.iloc[pair[i]] for i in range(n_src)]
    speaker_id_list = [s["speaker_ID"] for s in sources]
    sex_list = [s["sex"] for s in sources]
    length_list = [int(s["length"]) for s in sources]
    path_list = [s["origin_path"] for s in sources]
    id_l = [Path(s["origin_path"]).stem for s in sources]
    mixtures_id = f"{speaker_id_list[0]}_{id_l[0]}_{speaker_id_list[1]}_{id_l[1]}"

    max_length = max(length_list)
    sources_list = []
    for s_row in sources:
        abs_path = dnu_dir / s_row["origin_path"]
        s, sr = sf.read(str(abs_path), dtype="float32")
        if s.ndim > 1:
            s = np.mean(s, axis=1)
        if len(s) < max_length:
            s = np.pad(s, (0, max_length - len(s)), mode="constant")
        sources_list.append(s)

    sources_info = {
        "mixtures_id": mixtures_id,
        "speaker_id_list": speaker_id_list,
        "sex_list": sex_list,
        "path_list": path_list,
    }
    return sources_info, sources_list


def set_loudness(sources_list):
    """Randomize loudness of each speech source independently in [-33, -25] LUFS."""
    loudness_list = []
    meter = pyln.Meter(RATE)
    target_loudness_list = []
    sources_list_norm = []

    for s in sources_list:
        l_orig = float(meter.integrated_loudness(s))
        loudness_list.append(l_orig)
        target_loudness = random.uniform(MIN_LOUDNESS, MAX_LOUDNESS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            src = pyln.normalize.loudness(s, l_orig, target_loudness)
        if np.max(np.abs(src)) >= 1.0:
            src = s * MAX_AMP / max(float(np.max(np.abs(s))), EPS)
            target_loudness = float(meter.integrated_loudness(src))
        sources_list_norm.append(src)
        target_loudness_list.append(target_loudness)
    return loudness_list, target_loudness_list, sources_list_norm


def mix_sources(sources_list_norm):
    mixture_max = np.zeros_like(sources_list_norm[0])
    for src in sources_list_norm:
        mixture_max += src
    return mixture_max


def check_for_clipping(mixture_max, sources_list_norm):
    renormalize_loudness = []
    clip = False
    meter = pyln.Meter(RATE)
    peak = float(np.max(np.abs(mixture_max)))
    if peak > MAX_AMP:
        clip = True
        weight = MAX_AMP / peak
    else:
        weight = 1.0
    for src in sources_list_norm:
        renormalize_loudness.append(float(meter.integrated_loudness(src * weight)))
    return renormalize_loudness, clip


def compute_gain(loudness, renormalize_loudness):
    return [float(np.power(10.0, (renorm - orig) / 20.0)) for orig, renorm in zip(loudness, renormalize_loudness)]


def create_dnu2mix_df(
    dnu_md_file: pd.DataFrame,
    dnu_dir: Path,
    subset_name: str,
    n_src: int = 2,
    eval_mixtures: int = 3000,
    train_mixtures: Optional[int] = None,
):
    cols_md = ["mixture_ID"]
    cols_info = ["mixture_ID"]
    for i in range(n_src):
        cols_md.extend([f"source_{i + 1}_path", f"source_{i + 1}_gain"])
        cols_info.extend([f"speaker_{i + 1}_ID", f"speaker_{i + 1}_sex"])

    gen_train_n = (train_mixtures + 200) if (train_mixtures is not None and "train" in subset_name) else train_mixtures
    pairs = set_pairs(
        dnu_md_file,
        subset_name,
        n_src=n_src,
        eval_mixtures=eval_mixtures,
        train_mixtures=gen_train_n,
    )
    md_rows = []
    info_rows = []
    clip_counter = 0

    for pair in tqdm(pairs, desc=f"Loudness & Gains ({subset_name})"):
        sources_info, sources_list_max = read_sources(dnu_md_file, pair, n_src, dnu_dir)
        loudness, _, sources_list_norm = set_loudness(sources_list_max)
        if not all(np.isfinite(loudness)):
            continue
        mixture_max = mix_sources(sources_list_norm)
        renormalize_loudness, did_clip = check_for_clipping(mixture_max, sources_list_norm)
        if not all(np.isfinite(renormalize_loudness)):
            continue
        clip_counter += int(did_clip)
        gain_list = compute_gain(loudness, renormalize_loudness)

        row_md = [sources_info["mixtures_id"]]
        row_info = [sources_info["mixtures_id"]]
        for i in range(n_src):
            row_md.extend([sources_info["path_list"][i], gain_list[i]])
            row_info.extend([sources_info["speaker_id_list"][i], sources_info["sex_list"][i]])
        md_rows.append(row_md)
        info_rows.append(row_info)

    mixtures_md = pd.DataFrame(md_rows, columns=cols_md)
    mixtures_info = pd.DataFrame(info_rows, columns=cols_info)
    if "train" in subset_name:
        if train_mixtures is not None:
            assert len(mixtures_md) >= train_mixtures, f"Only created {len(mixtures_md)} valid train pairs < {train_mixtures}"
            keep_n = train_mixtures
        else:
            keep_n = (len(mixtures_md) // 100) * 100
        mixtures_md = mixtures_md.iloc[:keep_n].reset_index(drop=True)
        mixtures_info = mixtures_info.iloc[:keep_n].reset_index(drop=True)

    print(f"[{subset_name}] Created {len(mixtures_md)} pairs ({clip_counter} clipped -> peak-scaled to {MAX_AMP}).")
    return mixtures_md, mixtures_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dnu_dir", type=str, required=True)
    parser.add_argument("--dnu_md_dir", type=str, required=True)
    parser.add_argument("--metadata_outdir", type=str, required=True)
    parser.add_argument("--n_src", type=int, default=2)
    parser.add_argument("--eval_mixtures", type=int, default=3000)
    parser.add_argument("--train_mixtures", type=int, default=None, help="Optional target train mixtures using deduplicated cross-speaker pair reuse (e.g. 13900 for Libri2Mix train-100 size)")
    parser.add_argument("--seed", type=int, default=72)
    args = parser.parse_args()

    random.seed(args.seed)
    dnu_dir = Path(args.dnu_dir)
    md_in_dir = Path(args.dnu_md_dir)
    md_out_dir = Path(args.metadata_outdir)
    md_out_dir.mkdir(parents=True, exist_ok=True)

    for subset_name in ["train", "dev", "test"]:
        in_csv = md_in_dir / f"{subset_name}.csv"
        if not in_csv.exists():
            raise FileNotFoundError(f"Missing subset metadata CSV: {in_csv}")
        df_sub = pd.read_csv(in_csv)
        mix_df, info_df = create_dnu2mix_df(
            df_sub,
            dnu_dir,
            subset_name,
            n_src=args.n_src,
            eval_mixtures=args.eval_mixtures,
            train_mixtures=args.train_mixtures,
        )
        out_md = md_out_dir / f"dnu2mix_{subset_name}.csv"
        out_info = md_out_dir / f"dnu2mix_{subset_name}_info.csv"
        mix_df.to_csv(out_md, index=False)
        info_df.to_csv(out_info, index=False)
        print(f"Saved {out_md} and {out_info}")


if __name__ == "__main__":
    main()
