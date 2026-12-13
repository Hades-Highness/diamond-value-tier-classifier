"""Robust, *stateless* standardisation of raw diamond records.

The live in-class challenge uses "more challenging data quality", so nothing
here assumes the input is as tidy as train.csv. ``standardize`` turns any CSV
with the expected columns into a frame with

* float columns  : carat, depth, table, x, y, z   (NaN = unknown)
* string columns : cut, color, clarity            (canonical spelling or NaN)

Every rule is deterministic and uses no labels and no fitted statistics, so
the function can be applied to train/dev/test/live data before any
cross-validation split without leaking information.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

import numpy as np
import pandas as pd

from configs.config import CATEGORY_LEVELS, FEATURE_COLS, ID_COL, NUMERIC_COLS, TARGET_COL

# Tokens that people (and spreadsheet exports) use to mean "missing".
MISSING_TOKENS = {
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "?", "??", "-", "--", "---",
    "missing", "unknown", "unk", "#n/a", "#value!", "#ref!", "not available", "blank",
}

# Physically plausible ranges (deliberately generous). Values outside become NaN
# and are later re-estimated from the other measurements (see features.py).
PLAUSIBLE_RANGE = {
    "carat": (0.10, 6.0),
    "depth": (40.0, 80.0),    # total depth %, = z / mean(x, y) * 100
    "table": (40.0, 95.0),    # table width %
    "x": (2.5, 12.0),         # length, mm
    "y": (2.5, 12.0),         # width, mm
    "z": (1.5, 8.0),          # depth, mm
}

_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?")

# --- canonical spellings and common variants (keys are normalised: lower-case,
# no spaces/punctuation) --------------------------------------------------------
_CUT_SYNONYMS = {
    "fair": "Fair", "fr": "Fair",
    "good": "Good", "gd": "Good",
    "verygood": "Very Good", "vgood": "Very Good", "vg": "Very Good", "vgd": "Very Good",
    "verygd": "Very Good",
    "premium": "Premium", "prem": "Premium", "prm": "Premium",
    "ideal": "Ideal", "idl": "Ideal", "excellent": "Ideal", "ex": "Ideal",
}
_COLOR_SYNONYMS = {c.lower(): c for c in CATEGORY_LEVELS["color"]}
# letters beyond J (K..Z) are worse than anything in the data: clip to "J"
_COLOR_SYNONYMS.update({c: "J" for c in "klmnopqrstuvwxyz"})
_CLARITY_SYNONYMS = {c.lower(): c for c in CATEGORY_LEVELS["clarity"]}
_CLARITY_SYNONYMS.update({
    "fl": "IF", "flawless": "IF", "internallyflawless": "IF",
    "i2": "I1", "i3": "I1", "included": "I1",
})
SYNONYMS = {"cut": _CUT_SYNONYMS, "color": _COLOR_SYNONYMS, "clarity": _CLARITY_SYNONYMS}


_HEADER_ALIASES = {
    "recordid": ID_COL, "id": ID_COL, "record": ID_COL,
    "carat": "carat", "carats": "carat", "weight": "carat", "caratweight": "carat",
    "cut": "cut", "cutgrade": "cut",
    "color": "color", "colour": "color", "colorgrade": "color", "colourgrade": "color",
    "clarity": "clarity", "claritygrade": "clarity",
    "depth": "depth", "depthpct": "depth", "depthpercent": "depth", "totaldepth": "depth",
    "table": "table", "tablepct": "table", "tablepercent": "table", "tablewidth": "table",
    "x": "x", "length": "x", "y": "y", "width": "y", "z": "z",
    "valueband": TARGET_COL, "label": TARGET_COL, "tier": TARGET_COL, "class": TARGET_COL,
}


def canonical_header(name) -> str:
    """'Carat (ct)' -> 'carat', ' Depth % ' -> 'depth', 'Record ID' -> 'record_id'."""
    s = str(name).strip().lower().lstrip("﻿")
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)              # drop units in brackets
    s = s.replace("%", "pct")
    key = re.sub(r"[^a-z0-9]", "", s)
    if key in _HEADER_ALIASES:
        return _HEADER_ALIASES[key]
    key2 = re.sub(r"(pct|mm|ct)$", "", key)              # 'depthpct' -> 'depth', 'xmm' -> 'x'
    return _HEADER_ALIASES.get(key2, s.strip().replace(" ", "_"))


def _key(value: str) -> str:
    """Normalise a raw category string to a lookup key."""
    s = str(value).strip().lower()
    s = re.sub(r"^(cut|colou?r|clarity)\s*[:=]?\s*", "", s)   # e.g. "color: G"
    return re.sub(r"[^a-z0-9]", "", s)


def parse_numeric(series: pd.Series, stats: Counter, col: str) -> pd.Series:
    """Parse messy numeric strings ("0,52", " 61.2 % ", "0.5ct") into floats."""
    def parse_one(val):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        if isinstance(val, (int, float, np.integer, np.floating)):
            return float(val)
        s = str(val).strip().lower()
        if s in MISSING_TOKENS:
            return np.nan
        s = s.replace(" ", "")
        if "," in s and "." not in s:      # decimal comma  "0,52" -> "0.52"
            s = s.replace(",", ".")
        else:                              # thousands sep. "1,234.5" -> "1234.5"
            s = s.replace(",", "")
        m = _NUMBER_RE.search(s)
        if m is None:
            stats[f"{col}: unparseable -> NaN"] += 1
            return np.nan
        if m.group() != s:
            stats[f"{col}: stripped non-numeric text"] += 1
        return float(m.group())

    uniques = pd.unique(series.astype(object))
    lookup = {u: parse_one(u) for u in uniques}
    return series.astype(object).map(lookup).astype(float)


def normalize_category(series: pd.Series, col: str, stats: Counter) -> pd.Series:
    """Map raw strings to canonical levels; exact -> synonym -> typo-tolerant."""
    syn = SYNONYMS[col]
    canonical = set(CATEGORY_LEVELS[col])

    def norm_one(val):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        raw = str(val)
        if raw.strip().lower() in MISSING_TOKENS:
            return np.nan
        if raw in canonical:
            return raw
        k = _key(raw)
        if k in syn:
            stats[f"{col}: re-spelled"] += 1
            return syn[k]
        if col == "clarity":               # 'l'/'|' typed instead of '1'
            k2 = k.replace("l", "1") if not k.startswith("fl") else k
            if k2 in syn:
                stats[f"{col}: re-spelled"] += 1
                return syn[k2]
        if len(k) >= 4:                    # typo tolerance only for long words
            match = difflib.get_close_matches(k, list(syn), n=1, cutoff=0.75)
            if match:
                stats[f"{col}: fuzzy-matched typo"] += 1
                return syn[match[0]]
        stats[f"{col}: unknown value -> NaN"] += 1
        return np.nan

    uniques = pd.unique(series.astype(object))
    lookup = {u: norm_one(u) for u in uniques}
    return series.astype(object).map(lookup)


def standardize(df: pd.DataFrame, return_report: bool = False):
    """Return a clean copy of ``df`` (+ optional Counter of every fix applied).

    Steps
    1. normalise column names (case/whitespace) and add missing feature columns;
    2. parse numerics robustly and canonicalise categories;
    3. unit fixes: depth/table given as fractions (0.62) -> percentages (62);
    4. physically impossible values (<=0, outside PLAUSIBLE_RANGE) -> NaN.
    Cross-column consistency checks and imputation happen later in
    features.GeometryImputer because they need statistics fitted on training data.
    """
    stats: Counter = Counter()
    out = df.copy()
    out.columns = [canonical_header(c) for c in out.columns]
    out = out.loc[:, ~out.columns.duplicated()]          # keep the first of duplicate headers
    for c in FEATURE_COLS:
        if c not in out.columns:
            stats[f"{c}: column absent -> all NaN"] += len(out)
            out[c] = np.nan

    for c in NUMERIC_COLS:
        out[c] = parse_numeric(out[c], stats, c)
    for c in CATEGORY_LEVELS:
        out[c] = normalize_category(out[c], c, stats)

    # Fractions instead of percentages (e.g. depth 0.618 instead of 61.8)
    for c in ("depth", "table"):
        frac = out[c].between(0.30, 1.0, inclusive="both")
        if frac.any():
            stats[f"{c}: fraction x100"] += int(frac.sum())
            out.loc[frac, c] = out.loc[frac, c] * 100

    # Impossible values -> NaN (they will be re-estimated, not trusted)
    for c, (lo, hi) in PLAUSIBLE_RANGE.items():
        bad = out[c].notna() & ~out[c].between(lo, hi)
        if bad.any():
            stats[f"{c}: implausible value -> NaN"] += int(bad.sum())
            out.loc[bad, c] = np.nan

    for c in FEATURE_COLS:
        stats[f"{c}: missing after cleaning"] = int(out[c].isna().sum())

    keep = [c for c in [ID_COL] + FEATURE_COLS + [TARGET_COL] if c in out.columns]
    out = out[keep].reset_index(drop=True)
    return (out, stats) if return_report else out


def load_csv(path, return_report: bool = False):
    """Read every column as text first, so that messy values cannot break parsing."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True,
                      encoding_errors="replace")
    return standardize(raw, return_report=return_report)
