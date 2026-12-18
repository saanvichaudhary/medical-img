"""Build a reading queue from the per-image tables saved in results/.

No images are needed. True labels are used for the impact number and the site
curves only, and are never sent to the browser for a single case.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
from functools import lru_cache
from pathlib import Path

from .impact import impact
from .rules import DEFAULT_THR, decide

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DEFAULT_RUN = "E0_none_s0"
TABLES = {"phase3.csv": None, "external_phase3.csv": "external"}  # file -> default source
MIN_ANSWERED = 10  # below this, an error rate means nothing


def list_runs() -> list[str]:
    return sorted(d.name for d in RESULTS.iterdir()
                  if any((d / table).is_file() for table in TABLES))


def _number(row: dict, name: str) -> float | None:
    try:
        value = float(row.get(name) or "nan")
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _case_id(filename: str | None, external: bool, index: int) -> str:
    """An id that does not reveal the diagnosis, which the filenames contain."""
    if not filename:
        return f"CASE-{index:04d}"
    if external:
        return "EXT-" + hashlib.sha1(filename.encode()).hexdigest()[:8].upper()
    return re.sub(r"_[01]$", "", Path(filename).stem)


@lru_cache(maxsize=32)
def load_run(run: str) -> tuple[dict, ...]:
    """Every test case of a run. Raises KeyError for an unknown run."""
    if run not in list_runs():
        raise KeyError(run)
    cases = []
    for table, default_source in TABLES.items():
        path = RESULTS / run / table
        if not path.is_file():
            continue
        with open(path, newline="") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                if row.get("split", "test") != "test":
                    continue
                p, label = _number(row, "mc_mean"), _number(row, "label")
                if p is None:
                    p = _number(row, "prob")
                if p is None or label is None:
                    continue
                filename = row.get("filename") or None
                cases.append({
                    "id": _case_id(filename, default_source == "external", i),
                    "filename": filename,
                    "source": row.get("source") or default_source or "unknown",
                    "label": int(label),
                    "p": p,
                    "mc_std": _number(row, "mc_std"),
                    "entropy": _number(row, "entropy"),
                    "lung_frac": _number(row, "lung_frac"),
                })
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError(f"{run}: duplicate case ids")
    return tuple(cases)


def sources(run: str) -> list[dict]:
    names = [c["source"] for c in load_run(run)]
    return [{"name": s, "n": names.count(s)} for s in sorted(set(names))]


def _decide(case: dict, thr: float) -> dict:
    return decide(case["p"], case["mc_std"] or 0.0, case["entropy"] or 0.0, thr)


def describe(case: dict, thr: float) -> dict:
    """The case as the browser sees it. Used for both replay and live cases."""
    result = _decide(case, thr)
    p, group = case["p"], result["group"]
    leaning = "towards TB" if p >= 0.5 else "away from TB"
    reason = {
        "HIGH": "Looks like past TB cases.",
        "CHECK": f"Model is unsure, leans {leaning}.",
        "LOW": "Little that looks like TB.",
    }[group]
    confidence = max(p, 1 - p)
    return {
        "id": case["id"],
        "source": case.get("source"),
        "group": group,
        "key": result["key"],
        "reason": reason,
        "certainty": min(4, 1 + int((confidence - 0.5) * 8)),  # 1 to 4 dots
        "score": p,
        "mc_std": case["mc_std"],
        "entropy": case["entropy"],
        "lung_frac": case["lung_frac"],
    }


def queue(run: str, site: str | None = None, thr: float = DEFAULT_THR,
          site_thr: dict[str, float] | None = None) -> dict:
    """Ranked cases, plus how much earlier TB cases are read."""
    cases = [c for c in load_run(run) if site in (None, c["source"])]
    shown = [describe(c, (site_thr or {}).get(c["source"], thr)) for c in cases]
    order = sorted(range(len(cases)), key=lambda i: (-shown[i]["key"], shown[i]["id"]))
    for i in order:
        shown[i]["has_image"] = find_image(run, cases[i]["id"]) is not None
    return {
        "cases": [shown[i] for i in order],
        "impact": impact([c["label"] for c in cases], order),
        "tb_cases": sum(c["label"] for c in cases),
    }


def site_curve(run: str, site: str) -> dict:
    """Coverage and error at each threshold the slider can take.

    Covered cases are those not sent to CHECK. An error is a covered case in the
    wrong group. Referring cases at random leaves the error rate unchanged on
    average, so that baseline is the error when every case is covered.
    """
    cases = [c for c in load_run(run) if c["source"] == site]
    points = []
    for step in range(50, 100):
        thr = step / 100
        groups = [(_decide(c, thr)["group"], c["label"]) for c in cases]
        answered = [(g == "HIGH") != (y == 1) for g, y in groups if g != "CHECK"]
        points.append({
            "thr": thr,
            "coverage": len(answered) / len(cases),
            "answered": len(answered),
            "error": (sum(answered) / len(answered)
                      if len(answered) >= MIN_ANSWERED else None),
        })
    wrong = sum((c["p"] >= 0.5) != (c["label"] == 1) for c in cases)
    return {"site": site, "n": len(cases), "points": points, "random": wrong / len(cases)}


def find_image(run: str, case_id: str) -> Path | None:
    """The image file for a case, if someone has built variants/ locally.

    Set TB_IMAGES to read from another folder. Only names listed in the results
    table are looked up, so a request cannot reach other files.
    """
    folder = Path(os.environ.get("TB_IMAGES", ROOT / "variants" / "none"))
    if not folder.is_dir():
        return None
    for case in load_run(run):
        if case["id"] == case_id and case["filename"]:
            path = folder / Path(case["filename"]).name
            return path if path.is_file() else None
    return None
