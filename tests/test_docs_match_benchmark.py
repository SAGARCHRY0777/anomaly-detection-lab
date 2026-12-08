"""The README and the lessons quote the benchmark's results. This checks that they still match.

Every results table in docs/ was written by hand once and then drifted: seven
lessons quoted figures the code no longer produced, and two of them stated a
conclusion the data contradicted. Prose is the part of a repository with no
compiler, so it rots silently.

This re-runs the benchmark and checks every figure in every results table of
README.md and docs/ against the one cell the run prints for that detector,
metric and configuration -- not against any number the run prints anywhere,
which let a recall pass as a false-alarm rate. A results table is one with a
metric column (event recall, FA/10k, delay, pt/PA F1, or an anomaly type); a
header ending in "(raw)" means the --no-debounce run. Its rows must name a
detector the benchmark prints, and its numbers must sit under a metric column.
Figures written in prose are not checked, so the lessons keep them in tables.

It is slow -- it executes the benchmark twice, with and without debounce,
because the lessons quote both -- so it is marked ``slow`` and skippable with
``-m "not slow"``.

If it fails, the fix is almost never to edit an expected value here. It is to
regenerate the table from a run.
"""

from __future__ import annotations

import re
import subprocess
import sys
from itertools import takewhile
from pathlib import Path

import pytest

from adlab.data import ANOMALY_KINDS

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
KINDS = [k[:11] for k in ANOMALY_KINDS]   # as the per-type table prints them
METRICS = ["recall", "fa", "delay", "pt f1", "pa f1"]

# Labels the README and lessons use -> the name the benchmark prints. A trailing
# "(lesson N)" is dropped before the lookup.
ALIASES = {
    "z-score (global)": "zscore (global)",
    "zscore (global)": "zscore (global)",
    "robust z (rolling)": "robust z (rolling)",
    "stuck detector": "stuck detector",
    "mahalanobis": "mahalanobis",
    "pca t2": "pca T2",
    "pca t²": "pca T2",
    "pca spe": "pca SPE",
    "isolation forest": "isolation forest",
    "isolation forest (raw sensors)": "isolation forest",
    "raw standardised sensors": "isolation forest",
    "residuals from lesson 7": "iforest on residuals",
    "isolation forest on residuals": "iforest on residuals",
    "knn distance": "kNN distance",
    "lof": "LOF",
    "residual (ridge)": "residual (ridge)",
    "residual (ridge, lags)": "residual (ridge)",
    "residual model (ridge + lags)": "residual (ridge)",
    "iforest on residuals": "iforest on residuals",
    "residual + cusum": "residual + CUSUM",
    "autoencoder": "autoencoder",
    "matrix profile": "matrix profile",
    "ensemble": "ENSEMBLE",
    "ensemble (residual+cusum, spe, stuck, z)": "ENSEMBLE",
}

_MAIN_ROW = re.compile(
    r"^(.{22})\s*([\d.]+)\s+([\d.]+)\s+(-|[\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$"
)
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(%?)(?![\w.])")


def _parse(stdout: str, config: str) -> dict[tuple[str, str, str], str]:
    """{(config, detector, metric): the string printed}, from the main and per-type tables."""
    out, mode = {}, None
    for line in stdout.splitlines():
        if line.startswith("detector"):
            mode = "main" if "evt recall" in line else "per"
        elif line.startswith("Read it"):
            mode = None
        elif mode == "main" and (m := _MAIN_ROW.match(line)):
            out |= {(config, m.group(1).strip(), k): v for k, v in zip(METRICS, m.groups()[1:6])}
        elif mode == "per" and len(cells := line[22:].split()) == len(KINDS):
            out |= {(config, line[:22].strip(), k): v for k, v in zip(KINDS, cells)}
    return out


@pytest.fixture(scope="module")
def printed() -> dict[tuple[str, str, str], str]:
    """Every cell both documented runs print."""
    merged = {}
    for args, config in (([], "debounce"), (["--no-debounce"], "raw")):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "benchmark.py"), *args],
            capture_output=True, text=True, timeout=1800, cwd=ROOT,
        )
        assert proc.returncode == 0, f"benchmark {args} failed:\n{proc.stderr[-2000:]}"
        merged |= _parse(proc.stdout, config)
    assert merged, "could not parse the benchmark output"
    return merged


def _column(header: str) -> tuple[str, str] | None:
    """Table header -> (config, metric), or None for a column that quotes no benchmark figure."""
    h = re.sub(r"[*`]", "", header).strip().lower()
    config = "raw" if "(raw)" in h else "debounce"
    h = re.sub(r"\s*\(.*?\)", "", h)
    if h[:11] in KINDS:
        return config, h[:11]
    if h.endswith("recall"):
        return config, "recall"
    if h.replace(" ", "").startswith("fa/10k") or h.startswith("false alarms"):
        return config, "fa"
    if h in ("delay", "pt f1", "pa f1"):
        return config, h
    return None


def _cells(line: str) -> list[str]:
    return line.strip().strip("|").split("|")


def _quoted():
    """Every figure in a results table as (page, detector, (config, metric), match), plus problems."""
    found, problems = [], []
    for page in PAGES:
        lines = page.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines[:-1]):
            if not (line.startswith("|") and lines[i + 1].startswith("|---")):
                continue
            cols = [_column(h) for h in _cells(line)]
            if not any(cols):
                continue
            for row in takewhile(lambda r: r.startswith("|"), lines[i + 2:]):
                cells = _cells(row)
                label = re.sub(r"[*`]|\s*\(lesson \d+\)", "", cells[0]).strip().lower()
                detector = ALIASES.get(label)
                if detector is None:
                    problems.append(f"{page.name}: row {cells[0].strip()!r} names no detector "
                                    "the benchmark prints (add it to ALIASES?)")
                    continue
                for col, cell in zip(cols[1:], cells[1:]):
                    for m in _NUMBER.finditer(cell):
                        if col is None:
                            problems.append(f"{page.name}: {detector}: {cell.strip()!r} sits "
                                            "under a column that names no metric")
                        else:
                            found.append((page.name, detector, col, m))
    return found, problems


@pytest.mark.slow
def test_lesson_tables_match_the_benchmark(printed):
    """Every figure in a results table is the exact cell the benchmark prints for it."""
    found, bad = _quoted()
    assert len(found) >= 80, f"expected the README's and lessons' tables, found {len(found)} figures"
    assert {page for page, *_ in found} >= {"README.md"}, "the README's table was not read"

    for page, detector, (config, metric), m in found:
        got = printed.get((config, detector, metric))
        want = float(m.group(1)) / (100 if m.group(2) else 1)
        if got is None or got == "-" or abs(float(got) - want) > 1e-9:
            run = "--no-debounce" if config == "raw" else "default"
            bad.append(f"{page}: {detector} / {metric} quotes {m.group(0)}; "
                       f"the {run} run prints {got}")

    assert not bad, (
        "README / lesson tables disagree with examples/benchmark.py.\n"
        "Regenerate the table from a run rather than editing this test:\n  "
        + "\n  ".join(bad)
    )


@pytest.mark.slow
def test_isolation_forest_really_is_zero_on_raw_features(printed):
    """Lesson 5 tells the reader a row of zeros is the result, not a broken build.

    That claim is load-bearing -- it decides whether a reader trusts the lesson
    or files a bug -- so it is asserted rather than assumed: the row lesson 5
    quotes, cell by cell, not any zero printed anywhere.
    """
    row = {k: v for (c, d, k), v in printed.items() if c == "debounce" and d == "isolation forest"}
    assert (row["recall"], row["fa"], row["delay"]) == ("0.00", "0.00", "-"), \
        f"lesson 5's zero row no longer holds: {row}"
    assert all(row[k] == "0.00" for k in KINDS), f"lesson 5 says 0.00 on all six types: {row}"
    assert float(printed[("debounce", "iforest on residuals", "recall")]) > 0.5, (
        "the representation-beats-algorithm contrast in lesson 5 no longer holds"
    )
