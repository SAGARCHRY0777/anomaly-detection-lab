"""
Draw the two README pictures from the code itself, so neither can drift from it.

    python examples/plot.py        (runs the full benchmark once, about 1-2 minutes)

  docs/img/how-it-works.png   one sensor fault, and the residual that exposes it
  docs/img/results.png        event recall and false alarms, read from benchmark.py's own table

Each picture is also written as *-dark.png for GitHub's dark theme.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adlab import data  # noqa: E402
from adlab.residual import ResidualDetector  # noqa: E402
from adlab.threshold import persistence, quantile_threshold  # noqa: E402

OUT = ROOT / "docs" / "img"
# file suffix -> colours; the dark one sits on GitHub's dark page colour
THEMES = {
    "": dict(bg="white", ink="#191919", dim="#666666", grid="#e4e4e4", blue="#257de0", red="#dc3c3d", span=0.10),
    "-dark": dict(bg="#0d1117", ink="#e6edf3", dim="#9da7b3", grid="#30363d", blue="#58a6ff", red="#f85149", span=0.16),
}

# README label -> benchmark name, in README order
SHOWN = {
    "z-score (global)": "zscore (global)",
    "Isolation Forest, raw sensors": "isolation forest",
    "PCA SPE": "pca SPE",
    "Autoencoder": "autoencoder",
    "Ensemble": "ENSEMBLE",
    "Isolation Forest, on residuals": "iforest on residuals",
    "Residual model (ridge + lags)": "residual (ridge)",
}


def style(c: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 11, "text.color": c["ink"], "axes.labelcolor": c["dim"],
        "xtick.color": c["dim"], "ytick.color": c["dim"], "axes.edgecolor": c["grid"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.facecolor": c["bg"], "figure.facecolor": c["bg"], "savefig.facecolor": c["bg"],
    })


def parse(table: str) -> dict[str, tuple[float, float]]:
    """{detector: (event recall, false alarms / 10k)} from benchmark.py's first table."""
    rows = {}
    for line in table.split("Per-anomaly-type")[0].splitlines():
        m = re.match(r"(.{22}) +(\d\.\d\d) +(\d+\.\d\d) ", line)
        if m:
            rows[m[1].strip()] = (float(m[2]), float(m[3]))
    missing = set(SHOWN.values()) - set(rows)
    if missing:
        raise SystemExit(f"benchmark.py no longer prints: {sorted(missing)}")
    return rows


def results(rows: dict, c: dict, suffix: str) -> None:
    names = list(SHOWN)
    y = np.arange(len(names))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, width_ratios=[1, 1])
    for ax, col, title, fmt in ((left, 0, "Injected faults caught (higher is better)", "{:.0%}"),
                                (right, 1, "False alarms per 10k samples (lower is better)", "{:.2f}")):
        vals = [rows[SHOWN[n]][col] for n in names]
        ax.barh(y, vals, height=0.5, color=c["blue"])
        for yi, v in zip(y, vals):
            ax.annotate(fmt.format(v), (v, yi), xytext=(6, 0), textcoords="offset points", va="center")
        ax.set_title(title, loc="left", fontsize=11, color=c["dim"])
        ax.set_xlim(0, max(vals) * 1.2)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    left.set_yticks(y, names, color=c["ink"])
    fig.suptitle("The same Isolation Forest goes from blind to useful once it is fed residuals",
                 x=0.012, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.02, "Simulated 6-sensor machine, 20 test runs, 40 injected faults, one seed (7). "
                          "Threshold set on separate fault-free runs.", color=c["dim"], fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(OUT / f"results{suffix}.png", dpi=160)
    plt.close(fig)


def fault_run() -> dict:
    """Fit the residual model, inject one fault, and check the picture's claim before anything is drawn."""
    train, _ = data.make_dataset(n_train=16, n_test=0, length=2000, seed=7)
    X, _, _, rid = data.stack(train)
    det = ResidualDetector(lags=5, alpha=1.0).fit(X, rid)
    calib = np.concatenate([det.score(data.simulate_run(2000, seed=10_000 + i).X) for i in range(6)])
    thr = quantile_threshold(calib, 0.001)

    run = data.inject(data.simulate_run(2000, seed=3), "correlation_break", "egt", 900, 160)
    score, egt = det.score(run.X), run.X[:, data.SENSORS.index("egt")]
    alarm = persistence(score > thr, k=2, n=3)
    ev = run.events[0]
    lo, hi = np.quantile(X[:, data.SENSORS.index("egt")], [0.001, 0.999])
    hit, false = alarm[ev.start:ev.end].mean(), int(np.delete(alarm, np.s_[ev.start:ev.end + 3]).sum())
    print(f"how-it-works: fault EGT {egt[run.y].min():.0f}-{egt[run.y].max():.0f}, normal in training {lo:.0f}-{hi:.0f}, "
          f"alarm on {hit:.0%} of the fault, {false} alarm samples outside")
    if egt[run.y].max() > hi or egt[run.y].min() < lo:
        raise SystemExit("the picture's claim is false: the fault leaves the normal range")
    return dict(ev=ev, egt=egt, score=score, thr=thr, lo=lo, hi=hi, hit=hit, false=false)


def how_it_works(r: dict, c: dict, suffix: str) -> None:
    ev, egt, score, thr, lo, hi = r["ev"], r["egt"], r["score"], r["thr"], r["lo"], r["hi"]
    t = np.arange(len(egt))
    fig, (top, bot) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
    for ax in (top, bot):
        ax.axvspan(ev.start, ev.end, color=c["red"], alpha=c["span"], lw=0)
        ax.grid(axis="y", color=c["grid"], lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    for y, name, dy in ((lo, "lowest normal", -15), (hi, "highest normal", 5)):
        top.axhline(y, color=c["dim"], lw=1.5, dashes=(6, 4))
        top.annotate(f"{name} {y:.0f}", (1, y), xycoords=("axes fraction", "data"), xytext=(0, dy),
                     textcoords="offset points", ha="right", color=c["dim"])
    top.set_ylim(lo - 70, hi + 70)
    top.plot(t, egt, color=c["blue"], lw=1.6)
    top.set_title("The sensor itself: the temperature stays inside its normal range",
                  loc="left", fontsize=11, color=c["dim"])
    top.annotate("fault is here", ((ev.start + ev.end) / 2, 0), xycoords=("data", "axes fraction"),
                 xytext=(0, 34), textcoords="offset points", ha="center")
    bot.semilogy(t, score, color=c["blue"], lw=1.2)
    bot.axhline(thr, color=c["dim"], lw=1.5, dashes=(6, 4))
    bot.annotate(f"alarm threshold {thr:.0f}", (1, thr), xycoords=("axes fraction", "data"),
                 xytext=(0, 5), textcoords="offset points", ha="right", color=c["dim"])
    bot.set_title("What the residual model sees: how far the readings are from what the other sensors predict",
                  loc="left", fontsize=11, color=c["dim"])
    bot.set_xlabel("sample")
    fig.suptitle("This fault never leaves the normal range, so a fixed limit misses it",
                 x=0.012, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.012, f"One simulated run, showing one of the six fault kinds. Alarm active on {r['hit']:.0%} "
                           f"of the fault, {r['false']} alarm samples outside it.", color=c["dim"], fontsize=9.5)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    fig.savefig(OUT / f"how-it-works{suffix}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fault = fault_run()
    table = subprocess.run([sys.executable, str(ROOT / "examples" / "benchmark.py")],
                           capture_output=True, text=True, encoding="utf-8", check=True).stdout
    rows = parse(table)
    for suffix, colours in THEMES.items():
        style(colours)
        how_it_works(fault, colours, suffix)
        results(rows, colours, suffix)
    print("wrote", *(p.relative_to(ROOT) for p in sorted(OUT.glob("*.png"))))
