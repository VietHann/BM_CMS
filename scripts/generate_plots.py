#!/usr/bin/env python3
"""
Generate 300-DPI publication figures for VietHann/BM_CMS from verified
DNU-2Mix (3.0s-10.0s, 8 kHz, full-length, FP32 test eval) metrics and logs.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "experiments" / "dnu2mix_3_10s"
FIG_DIR = ROOT / "assets" / "figures"

MODELS = [
    {
        "key": "mamba_tasnet_s",
        "label": "Mamba-TasNet Size S (7.93M)",
        "short": "Mamba-TasNet S",
        "color": "#1f77b4",
        "dir": EXP_DIR / "mamba_tasnet_s",
    },
    {
        "key": "sepformer",
        "label": "SepFormer Vanilla (25.68M)",
        "short": "SepFormer",
        "color": "#d62728",
        "dir": EXP_DIR / "sepformer",
    },
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})


def load_metrics_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_test_metrics(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_test_results(path: Path) -> dict[str, np.ndarray]:
    sisdr, sisdri, sdr, sdri, infer_ms = [], [], [], [], []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sisdr.append(float(row["si_sdr"]))
            sisdri.append(float(row["si_sdri"]))
            sdr.append(float(row["sdr"]))
            sdri.append(float(row["sdri"]))
            infer_ms.append(float(row["infer_ms"]))
    return {
        "si_sdr": np.asarray(sisdr, dtype=np.float64),
        "si_sdri": np.asarray(sisdri, dtype=np.float64),
        "sdr": np.asarray(sdr, dtype=np.float64),
        "sdri": np.asarray(sdri, dtype=np.float64),
        "infer_ms": np.asarray(infer_ms, dtype=np.float64),
    }


def plot_training_curves(out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharex=True)
    ax_tsisdr, ax_vsisdr = axes[0]
    ax_loss, ax_lr = axes[1]

    for m in MODELS:
        rows = load_metrics_jsonl(m["dir"] / "metrics.jsonl")
        epochs = np.array([r["epoch"] for r in rows])
        train_sisdri = np.array([r["train_si_sdri"] for r in rows])
        train_loss = np.array([r["train_loss"] for r in rows])
        lrs = np.array([r["lr"] for r in rows])

        val_pairs = [(r["epoch"], r["valid_si_sdr"]) for r in rows if r["valid_si_sdr"] is not None]
        veps = np.array([p[0] for p in val_pairs])
        vvals = np.array([p[1] for p in val_pairs])
        best_idx = int(np.argmax(vvals))
        best_ep, best_val = int(veps[best_idx]), float(vvals[best_idx])

        ax_tsisdr.plot(epochs, train_sisdri, color=m["color"], lw=1.9, label=m["label"])
        ax_vsisdr.plot(veps, vvals, "-o", color=m["color"], lw=1.9, ms=3.8, label=f"{m['short']} (best {best_val:.3f} dB @ Ep {best_ep})")
        ax_vsisdr.scatter([best_ep], [best_val], marker="*", s=220, color=m["color"], edgecolor="black", linewidth=0.7, zorder=6)

        ax_loss.plot(epochs, train_loss, color=m["color"], lw=1.9, label=m["label"])
        ax_lr.plot(epochs, lrs, color=m["color"], lw=1.9, label=f"{m['short']} (peak lr={lrs.max():.1e})")

    ax_tsisdr.set_title("Training SI-SDRi vs. Epoch")
    ax_tsisdr.set_ylabel("SI-SDRi (dB)")
    ax_tsisdr.legend(loc="lower right")

    ax_vsisdr.set_title("Validation SI-SDR vs. Epoch (DNU-2Mix 3.0s–10.0s, N=3,000)")
    ax_vsisdr.set_ylabel("SI-SDR (dB)")
    ax_vsisdr.legend(loc="lower right")

    ax_loss.set_title("Training PIT Loss (-SI-SDR) vs. Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(loc="upper right")

    ax_lr.set_title("Cosine Learning Rate Schedule (3-Epoch Warmup)")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_lr.legend(loc="upper right")

    fig.suptitle("DNU-2Mix (3.0s–10.0s, 8 kHz, Full-Length) — 200-Epoch Training Dynamics", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_test_comparison(out_path: Path) -> None:
    metrics_by_key = {m["key"]: load_test_metrics(m["dir"] / "test_eval_fp32" / "test_metrics.json") for m in MODELS}

    fig, (ax_q, ax_eff) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: quality bar comparison (Mean + Median)
    metric_specs = [
        ("SI-SDR Mean", "si_sdr_mean_db"),
        ("SI-SDR Median", "si_sdr_median_db"),
        ("SI-SDRi Mean", "si_sdri_mean_db"),
        ("SDR Mean", "sdr_mean_db"),
        ("SDR Median", "sdr_median_db"),
        ("SDRi Mean", "sdri_mean_db"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.36
    for idx, m in enumerate(MODELS):
        tm = metrics_by_key[m["key"]]
        vals = [tm[k] for _, k in metric_specs]
        offset = (idx - 0.5) * width
        bars = ax_q.bar(x + offset, vals, width, label=m["label"], color=m["color"], edgecolor="black", linewidth=0.5, alpha=0.92)
        for b, v in zip(bars, vals):
            ax_q.text(b.get_x() + b.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax_q.set_xticks(x)
    ax_q.set_xticklabels([lbl for lbl, _ in metric_specs], rotation=18, ha="right")
    ax_q.set_ylabel("Score (dB)")
    ax_q.set_ylim(0, 14.2)
    ax_q.set_title("Separation Quality on Held-Out Test Set (N=3,000, FP32)")
    ax_q.legend(loc="upper left")

    # Right panel: normalized efficiency trade-off summary with exact values
    eff_labels = ["Speedup\n(× realtime)", "1 / Latency\n(utt / sec)", "Params\n(Millions)", "Peak Eval VRAM\n(GiB)"]
    mamba_tm = metrics_by_key["mamba_tasnet_s"]
    sep_tm = metrics_by_key["sepformer"]
    raw_pairs = [
        (mamba_tm["speedup_x_realtime"], sep_tm["speedup_x_realtime"], lambda v: f"{v:.1f}×"),
        (1000.0 / mamba_tm["mean_infer_ms_per_utt"], 1000.0 / sep_tm["mean_infer_ms_per_utt"], lambda v: f"{v:.1f}/s\n({1000.0/v:.1f}ms)"),
        (mamba_tm["param_counts"]["total"] / 1e6, sep_tm["param_counts"]["total"] / 1e6, lambda v: f"{v:.2f}M"),
        (mamba_tm["peak_infer_vram_mib"] / 1024.0, sep_tm["peak_infer_vram_mib"] / 1024.0, lambda v: f"{v*1024:.0f} MiB"),
    ]
    y = np.arange(len(eff_labels))
    h = 0.34
    mamba_norm = [p[0] / max(p[0], p[1]) for p in raw_pairs]
    sep_norm = [p[1] / max(p[0], p[1]) for p in raw_pairs]

    b1 = ax_eff.barh(y - h / 2, mamba_norm, h, color=MODELS[0]["color"], edgecolor="black", linewidth=0.5, alpha=0.92, label=MODELS[0]["short"])
    b2 = ax_eff.barh(y + h / 2, sep_norm, h, color=MODELS[1]["color"], edgecolor="black", linewidth=0.5, alpha=0.92, label=MODELS[1]["short"])

    for bar, (mv, _, fmt) in zip(b1, raw_pairs):
        ax_eff.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2, fmt(mv), va="center", ha="left", fontsize=8.5, fontweight="bold")
    for bar, (_, sv, fmt) in zip(b2, raw_pairs):
        ax_eff.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2, fmt(sv), va="center", ha="left", fontsize=8.5, fontweight="bold")

    ax_eff.set_yticks(y)
    ax_eff.set_yticklabels(eff_labels)
    ax_eff.invert_yaxis()
    ax_eff.set_xlim(0, 1.38)
    ax_eff.set_xlabel("Relative Scale (Normalized per Row = 1.0)")
    ax_eff.set_title("Model Footprint & Inference Efficiency (FP32, G4)")
    ax_eff.legend(loc="lower right")

    fig.suptitle("DNU-2Mix (3.0s–10.0s) — FP32 Benchmark Summary (Quality vs. Efficiency)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_test_distributions(out_path: Path) -> None:
    res_by_key = {m["key"]: load_test_results(m["dir"] / "test_eval_fp32" / "test_results.csv") for m in MODELS}
    fig, (ax_hist, ax_cdf) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    bins = np.linspace(-2.0, 20.0, 45)
    for m in MODELS:
        arr = res_by_key[m["key"]]["si_sdr"]
        mean_v = float(np.mean(arr))
        med_v = float(np.median(arr))
        ax_hist.hist(arr, bins=bins, density=True, alpha=0.38, color=m["color"], edgecolor=m["color"], linewidth=0.8, label=f"{m['short']} (mean {mean_v:.2f}, med {med_v:.2f} dB)")
        ax_hist.axvline(mean_v, color=m["color"], linestyle="--", linewidth=1.6)

        sorted_v = np.sort(arr)
        cdf = np.arange(1, len(sorted_v) + 1) / len(sorted_v)
        pct_ge_10 = float(np.mean(arr >= 10.0) * 100.0)
        ax_cdf.plot(sorted_v, cdf * 100.0, color=m["color"], lw=2.1, label=f"{m['short']} ({pct_ge_10:.1f}% >= 10 dB)")

    ax_hist.set_title("Per-Sample Test SI-SDR Distribution (N=3,000)")
    ax_hist.set_xlabel("SI-SDR (dB)")
    ax_hist.set_ylabel("Density")
    ax_hist.set_xlim(-2.5, 20.5)
    ax_hist.legend(loc="upper left")

    ax_cdf.axvline(10.0, color="gray", linestyle=":", linewidth=1.4)
    ax_cdf.set_title("Empirical CDF of Test SI-SDR (N=3,000)")
    ax_cdf.set_xlabel("SI-SDR (dB)")
    ax_cdf.set_ylabel("Cumulative Percentage (%)")
    ax_cdf.set_xlim(-2.5, 20.5)
    ax_cdf.set_ylim(0, 102)
    ax_cdf.legend(loc="upper left")

    fig.suptitle("DNU-2Mix (3.0s–10.0s) — Sample-Level Robustness Across 3,000 Mixtures", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves(FIG_DIR / "dnu2mix_3_10s_training_curves.png")
    plot_test_comparison(FIG_DIR / "dnu2mix_3_10s_test_comparison.png")
    plot_test_distributions(FIG_DIR / "dnu2mix_3_10s_test_distributions.png")
    print("GENERATED_3_FIGURES_OK")


if __name__ == "__main__":
    main()
