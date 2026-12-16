"""Exploratory data analysis: tables and figures used in the report.

Run:  python -m src.eda
Outputs go to experiments/eda/tables/*.csv and experiments/eda/figures/*.png
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import cross_val_score

from . import plotstyle as ps
from .cleaning import standardize
from configs.config import (CATEGORY_LEVELS, DEV_CSV, FEATURE_COLS, LABEL_TO_INT, LABELS,
                            NUMERIC_COLS, ROOT, TEST_CSV, TRAIN_CSV)
from .features import CategoricalImputer, _cat_inputs
from .geometry import GeometryImputer

# EDA outputs (independent of the model version)
EDA_DIR = ROOT / "experiments" / "eda"
FIG_DIR = EDA_DIR / "figures"
TABLE_DIR = EDA_DIR / "tables"

warnings.filterwarnings("ignore")
plt = ps.plt


def overview(raw: dict) -> pd.DataFrame:
    rows = []
    for name, df in raw.items():
        r = {"split": name, "rows": len(df)}
        if "value_band" in df:
            vc = df.value_band.value_counts()
            for lab in LABELS:
                r[lab] = f"{vc.get(lab, 0)} ({vc.get(lab, 0) / len(df):.1%})"
        rows.append(r)
    return pd.DataFrame(rows)


def missing_table(raw: dict) -> pd.DataFrame:
    out = {}
    for name, df in raw.items():
        blank = df[FEATURE_COLS].apply(lambda c: c.str.strip().eq(""))
        out[name] = blank.sum()
        out[f"{name} %"] = (100 * blank.mean()).round(1)
    t = pd.DataFrame(out)
    t.loc["rows with >=1 missing"] = [
        int(raw[n][FEATURE_COLS].apply(lambda c: c.str.strip().eq("")).any(axis=1).sum())
        if not k.endswith("%") else np.nan for k in t.columns for n in [k.replace(" %", "")]]
    return t


def main():
    ps.apply()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {"train": TRAIN_CSV, "development": DEV_CSV, "test": TEST_CSV}
    raw = {k: pd.read_csv(p, dtype=str, keep_default_na=False) for k, p in paths.items()}
    clean, reports = {}, {}
    for k in raw:
        clean[k], reports[k] = standardize(raw[k], return_report=True)

    # ---- tables ----------------------------------------------------------
    overview(raw).to_csv(TABLE_DIR / "eda_overview.csv", index=False)
    missing_table(raw).to_csv(TABLE_DIR / "eda_missing.csv")
    tr = clean["train"]
    tr["tier"] = tr.value_band.map(LABEL_TO_INT)
    desc = tr[NUMERIC_COLS].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3)
    desc.to_csv(TABLE_DIR / "eda_numeric_summary.csv")

    # data-quality issues found by the standardiser and the consistency check
    geo = GeometryImputer().fit(tr)
    dq = []
    for k in clean:
        rep = reports[k]
        _, flags, _ = geo.transform(clean[k], return_flags=True)
        dq.append({"split": k,
                   "impossible values (0 or out of range)": sum(v for kk, v in rep.items()
                                                                if "implausible" in kk),
                   "inconsistent measurements repaired": int(flags.values.sum()),
                   "detail": "; ".join(f"{c}={int(n)}" for c, n in flags.sum().items() if n)})
    pd.DataFrame(dq).to_csv(TABLE_DIR / "eda_data_quality.csv", index=False)

    # physical relations: how tight are they on clean training rows?
    res = geo.residuals(tr)
    mad = lambda s: float(1.4826 * (s - s.median()).abs().median())  # noqa: E731
    facts = {
        "carat_volume_a": geo.a_, "carat_volume_b": geo.b_,
        "R1_xy_robust_sd": mad(res.R1.dropna()), "R1_xy_max_abs": float(res.R1.abs().max()),
        "R2_depth_robust_sd": mad(res.R2.dropna()),
        "R3_carat_robust_sd": mad(res.R3.dropna()),
        "R3_carat_q999": float(res.R3.abs().quantile(0.999)),
        "noise_scales": geo.scale_, "xy_ratio": geo.xy_ratio_,
        "rows_train": len(tr), "rows_with_missing_train":
            int(tr[FEATURE_COLS].isna().any(axis=1).sum()),
    }
    (TABLE_DIR / "eda_facts.json").write_text(json.dumps(facts, indent=2))

    # Spearman correlation with the ordered tier
    tr_feat = tr.copy()
    for c, lv in CATEGORY_LEVELS.items():
        tr_feat[c] = tr_feat[c].map({v: i for i, v in enumerate(lv)})
    corr = {c: stats.spearmanr(tr_feat[c], tr_feat.tier, nan_policy="omit")[0]
            for c in FEATURE_COLS}
    # partial association: clarity/colour vs tier *within* carat bands
    tr_feat["carat_band"] = pd.qcut(tr_feat.carat, 10, duplicates="drop")
    within = {}
    for c in ("color", "clarity", "cut"):
        rs = [stats.spearmanr(g[c], g.tier, nan_policy="omit")[0]
              for _, g in tr_feat.groupby("carat_band", observed=True) if g.tier.nunique() > 1]
        within[c] = np.nanmean(rs)
    ctab = pd.DataFrame({"spearman_with_tier": corr}).round(3)
    ctab["mean_within_carat_decile"] = pd.Series(within).round(3)
    ctab.to_csv(TABLE_DIR / "eda_correlations.csv")

    # Simpson-style confounding: better clarity -> smaller stones
    conf = tr.groupby("clarity").agg(n=("carat", "size"), mean_carat=("carat", "mean"),
                                     premium_share=("value_band", lambda s: (s == "Premium").mean()))
    conf = conf.reindex(CATEGORY_LEVELS["clarity"]).round(3)
    conf.to_csv(TABLE_DIR / "eda_clarity_confounding.csv")

    # How predictable is each grade from the measurements? (motivates marginalisation)
    Xg = geo.transform(tr)
    imp = CategoricalImputer().fit(Xg)
    pred_rows = []
    for c in CATEGORY_LEVELS:
        obs = Xg[c].notna()
        acc = cross_val_score(imp.models_[c].__class__(**imp.models_[c].get_params()),
                              _cat_inputs(Xg[obs]), Xg.loc[obs, c], cv=5).mean()
        pred_rows.append({"grade": c, "cv_accuracy_from_numerics": round(acc, 3),
                          "majority_baseline": round(Xg.loc[obs, c].value_counts(normalize=True).iloc[0], 3)})
    pd.DataFrame(pred_rows).to_csv(TABLE_DIR / "eda_grade_predictability.csv", index=False)

    # ---- figure 1: carat by tier ----------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.logspace(np.log10(0.2), np.log10(4.2), 45)
    for lab, col in zip(LABELS, ps.TIER_COLORS):
        v = tr.loc[tr.value_band == lab, "carat"].dropna()
        ax.hist(v, bins=bins, histtype="stepfilled", color=col, alpha=0.18)
        ax.hist(v, bins=bins, histtype="step", color=col, linewidth=2, label=lab)
    for t in (0.50, 1.01):
        ax.axvline(t, color=ps.MUTED, linewidth=1)
        ax.text(t * 1.03, ax.get_ylim()[1] * 0.92, f"{t:.2f} ct", color=ps.INK2, fontsize=8.5)
    ps.log_axis(ax, "x", [0.25, 0.5, 1, 2, 4])
    ax.set_xlabel("carat (log scale)")
    ax.set_ylabel("stones")
    ax.set_title("Carat separates the tiers, but the bands overlap")
    ax.legend(loc="upper right")
    ps.save(fig, FIG_DIR / "eda_carat_by_tier.png")

    # ---- figure 2: carat x clarity coloured by tier ----------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    rng = np.random.default_rng(0)
    d = tr.dropna(subset=["carat", "clarity"])
    yk = d.clarity.map({v: i for i, v in enumerate(CATEGORY_LEVELS["clarity"])})
    for lab, col in zip(LABELS, ps.TIER_COLORS):
        m = d.value_band == lab
        ax.scatter(d.carat[m], yk[m] + rng.uniform(-0.3, 0.3, m.sum()), s=9, color=col,
                   alpha=0.75, linewidths=0, label=lab)
    ps.log_axis(ax, "x", [0.25, 0.5, 1, 2, 3])
    ax.set_yticks(range(8), CATEGORY_LEVELS["clarity"])
    ax.set_xlabel("carat (log scale)")
    ax.set_ylabel("clarity (worst to best)")
    ax.set_title("The tier boundary moves left as clarity improves")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, markerscale=2.5,
              handletextpad=0.2, columnspacing=1.5)
    ax.set_title("The tier boundary moves left as clarity improves", pad=28)
    ps.save(fig, FIG_DIR / "eda_carat_clarity.png")

    # ---- figure 3: physical relations used for imputation -----------------
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    g = tr.dropna(subset=["carat", "x", "y", "z", "depth"])
    vol = g.x * g.y * g.z
    ax = axes[0]
    ax.scatter(vol, g.carat, s=6, color=ps.BLUE, alpha=0.5, linewidths=0)
    vv = np.logspace(np.log10(vol.min()), np.log10(vol.max()), 50)
    ax.plot(vv, np.exp(geo.a_ + geo.b_ * np.log(vv)), color=ps.ORANGE, linewidth=2,
            label=f"log carat = {geo.a_:.2f} + {geo.b_:.3f} log(xyz)")
    ps.log_axis(ax, "x", [40, 100, 200, 400])
    ps.log_axis(ax, "y", [0.25, 0.5, 1, 2, 3])
    ax.set_xlabel("x * y * z  (mm³, log)")
    ax.set_ylabel("carat (log)")
    ax.set_title("(a) Weight is proportional to volume")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    comp = 200 * g.z / (g.x + g.y)
    ok = (comp - g.depth).abs() < 2
    ax.scatter(g.depth[ok], comp[ok], s=6, color=ps.BLUE, alpha=0.5, linewidths=0,
               label="consistent")
    ax.scatter(g.depth[~ok], comp[~ok].clip(50, 75), s=22, color=ps.RED, linewidths=0,
               label=f"inconsistent (n={int((~ok).sum())})")
    ax.plot([54, 74], [54, 74], color=ps.ORANGE, linewidth=1.5)
    ax.set_xlabel("reported depth %")
    ax.set_ylabel("200 z / (x + y)")
    ax.set_title("(b) Depth % is defined by z, x, y")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    ps.save(fig, FIG_DIR / "eda_geometry.png")

    print(overview(raw).to_string(index=False))
    print(missing_table(raw).to_string())
    print(pd.read_csv(TABLE_DIR / "eda_data_quality.csv").to_string(index=False))
    print(ctab.to_string())
    print(conf.to_string())
    print(pd.read_csv(TABLE_DIR / "eda_grade_predictability.csv").to_string(index=False))
    print(desc.to_string())


if __name__ == "__main__":
    main()
