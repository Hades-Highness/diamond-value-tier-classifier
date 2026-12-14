"""File-level torture test for the live in-class challenge.

src/stress_test.py corrupts individual *cells*. This test attacks the *file*: separators,
encodings, header names, column order, missing/extra columns, units, junk lines, etc.
Each scenario rewrites development.csv (labels kept aside) and runs the real
prediction entry point (src.predict.predict_file) on it with the ACTIVE model version
(configs/config.py, DIAMOND_MODEL_VERSION) fitted on train.csv only, so the scores are
honest. A scenario passes if

  * prediction does not crash,
  * there is exactly one prediction per real data row, in the input order,
  * the record ids are preserved (when the file has them),
  * Macro-F1 stays close to the clean-file score.

Run:  python -m tests.torture_test
Results are written to experiments/model_vX.Y/torture_tests/<run_id>/ (results.csv and
run_manifest.json) and indexed in experiments/torture_test_history.csv.
"""
from __future__ import annotations

import json
import tempfile
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from datetime import datetime, timezone

import joblib

import src.predict as predict_module
from configs.config import DEV_CSV, EXPERIMENT_DIR, LABEL_TO_INT, LABELS, MODEL_NAME, TRAIN_CSV
from src.data import load_labeled_data
from src.pipeline import make_model
from src.predict import predict_file
from src.provenance import build_metadata

warnings.filterwarnings("ignore")
RAW = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
Y = RAW.pop("value_band").map(LABEL_TO_INT).to_numpy()
COLS = list(RAW.columns)                    # record_id, carat, cut, ..., z
rng = np.random.default_rng(0)


def write(df, path, sep=",", encoding="utf-8", header=True, pre="", post=""):
    text = df.to_csv(sep=sep, index=False, header=header, lineterminator="\n")
    Path(path).write_text(pre + text + post, encoding=encoding, newline="")


# --------------------------------------------------------------------------- scenarios
# each returns (dataframe-or-None, write kwargs, expected ids or None)
def s_clean(d):
    return d, {}


def s_semicolon_decimal_comma(d):            # European Excel export
    d = d.copy()
    for c in ["carat", "depth", "table", "x", "y", "z"]:
        d[c] = d[c].str.replace(".", ",", regex=False)
    return d, {"sep": ";"}


def s_tab(d):
    return d, {"sep": "\t"}


def s_pipe(d):
    return d, {"sep": "|"}


def s_utf8_bom(d):
    return d, {"encoding": "utf-8-sig"}


def s_utf16(d):                               # Excel "Unicode text"
    return d, {"encoding": "utf-16", "sep": "\t"}


def s_cp1252_symbols(d):                      # Windows encoding, en-dash / degree-ish junk
    d = d.copy()
    m = rng.random(len(d)) < 0.05
    d.loc[m, "table"] = "–"
    d.loc[rng.random(len(d)) < 0.05, "carat"] = d["carat"] + " ct"
    return d, {"encoding": "cp1252"}


def s_headers_with_units_shuffled(d):
    d = d.rename(columns={"record_id": "Record ID", "carat": "Carat (ct)", "cut": "Cut Grade",
                          "color": "Colour", "clarity": "CLARITY", "depth": "Depth %",
                          "table": "Table (%)", "x": "Length (mm)", "y": "Width (mm)",
                          "z": "Height (mm)"})
    cols = list(d.columns)
    rng.shuffle(cols)
    return d[cols], {}


def s_headers_xyz_words(d):                   # depth (mm) vs depth % ambiguity
    d = d.rename(columns={"x": "x (mm)", "y": "y (mm)", "z": "z (mm)", "depth": "depth_pct",
                          "table": "table_pct"})
    return d, {}


def s_extra_columns(d):
    d = d.copy()
    d.insert(3, "notes", rng.choice(["", "GIA cert", "chip on girdle", "n/a"], len(d)))
    d["shape"] = "Round"
    d["Unnamed: 0"] = np.arange(len(d)).astype(str)
    return d, {}


def s_no_record_id(d):
    return d.drop(columns="record_id"), {}


def s_missing_table_column(d):
    return d.drop(columns="table"), {}


def s_missing_clarity_column(d):
    return d.drop(columns="clarity"), {}


def s_dimensions_in_cm(d):
    d = d.copy()
    for c in "xyz":
        d[c] = (pd.to_numeric(d[c], errors="coerce") / 10).round(3).astype(str)
    return d, {}


def s_carat_in_points(d):                     # whole column x100 ("70" = 0.70 ct)
    d = d.copy()
    d["carat"] = (pd.to_numeric(d["carat"], errors="coerce") * 100).round(0).astype("Int64").astype(str)
    return d, {}


def s_carat_in_grams(d):                      # 1 ct = 0.2 g
    d = d.copy()
    d["carat"] = (pd.to_numeric(d["carat"], errors="coerce") * 0.2).round(3).astype(str)
    return d, {}


def s_fraction_percentages(d):
    d = d.copy()
    for c in ["depth", "table"]:
        d[c] = (pd.to_numeric(d[c], errors="coerce") / 100).round(4).astype(str)
    return d, {}


def s_grade_spellings(d):
    d = d.copy()
    cut = {"Ideal": ["Excellent", "IDEAL", "ideal cut", "Ideal."], "Premium": ["Prem.", "premium"],
           "Very Good": ["VG", "Very good", "very-good", "V. Good"], "Good": ["G00D", "Good"],
           "Fair": ["F", "fair"]}
    d["cut"] = [rng.choice(cut.get(v, [v])) for v in d.cut]
    d["color"] = [rng.choice([v, v.lower(), f"{v} (colorless)" if v in "DEF" else f"{v} (near colorless)",
                              f"Color {v}", f" {v} "]) if v else v for v in d.color]
    d["clarity"] = [rng.choice([v, v.lower(), v[:-1] + " " + v[-1] if v[-1].isdigit() else v,
                                v[:-1] + "-" + v[-1] if v[-1].isdigit() else v]) if v else v
                    for v in d.clarity]
    return d, {}


def s_cells_with_units(d):
    d = d.copy()
    for c, unit in [("carat", " ct"), ("depth", "%"), ("table", " %"), ("x", "mm"), ("y", " mm"),
                    ("z", "mm")]:
        m = rng.random(len(d)) < 0.5
        d.loc[m, c] = d.loc[m, c] + unit
    m = rng.random(len(d)) < 0.2
    d.loc[m, "x"] = " " + d.loc[m, "x"] + " "            # non-breaking spaces
    return d, {}


def s_sentinels(d):
    d = d.copy()
    for c in ["carat", "depth", "table", "x", "y", "z"]:
        m = rng.random(len(d)) < 0.05
        d.loc[m, c] = rng.choice(["0", "-1", "999", "#N/A", "n.a", "NULL", "-999", "."], m.sum())
    return d, {}


def s_unicode_minus_sci(d):
    d = d.copy()
    m = rng.random(len(d)) < 0.1
    d.loc[m, "carat"] = [f"{float(v):.2e}" if v else v for v in d.loc[m, "carat"]]
    m = rng.random(len(d)) < 0.05
    d.loc[m, "depth"] = "−" + d.loc[m, "depth"]               # unicode minus -> invalid
    return d, {}


def s_junk_lines(d):                          # title line, blank lines, repeated header, total
    head = ",".join(COLS)
    body = d.to_csv(index=False, header=False, lineterminator="\n").splitlines()
    mid = len(body) // 2
    lines = (["Diamond inventory export 2026-12-14", "", head] + body[:mid] + ["", head]
             + body[mid:] + ["", "Total rows: %d" % len(body)])
    return "\n".join(lines) + "\n", {}


def s_duplicate_rows(d):
    return d, {}                              # (duplicates appended in run(): see below)


def s_quoted_padded(d):
    d = d.applymap(lambda v: f"  {v}  ") if hasattr(d, "applymap") else d.map(lambda v: f"  {v}  ")
    return d, {"quote_all": True}


def s_swapped_x_z(d):                         # 20% of rows have x and z swapped
    d = d.copy()
    m = rng.random(len(d)) < 0.2
    d.loc[m, ["x", "z"]] = d.loc[m, ["z", "x"]].to_numpy()
    return d, {}


def s_combined(d):
    d, _ = s_grade_spellings(d)
    d, _ = s_cells_with_units(d)
    d, _ = s_sentinels(d)
    d, kw = s_semicolon_decimal_comma(d)
    d, _ = s_headers_with_units_shuffled(d)
    return d, {**kw, "encoding": "utf-8-sig"}


SCENARIOS = [s_clean, s_semicolon_decimal_comma, s_tab, s_pipe, s_utf8_bom, s_utf16,
             s_cp1252_symbols, s_headers_with_units_shuffled, s_headers_xyz_words,
             s_extra_columns, s_no_record_id, s_missing_table_column, s_missing_clarity_column,
             s_dimensions_in_cm, s_carat_in_points, s_carat_in_grams, s_fraction_percentages,
             s_grade_spellings, s_cells_with_units, s_sentinels, s_unicode_minus_sci,
             s_junk_lines, s_duplicate_rows, s_quoted_padded, s_swapped_x_z, s_combined]


def run(scenario, tmp: Path):
    name = scenario.__name__[2:]
    d, kw = scenario(RAW.copy())
    y, ids = Y, RAW.record_id.to_numpy()
    if name == "duplicate_rows":               # 50 rows repeated at the end
        extra = d.iloc[:50]
        d = pd.concat([d, extra], ignore_index=True)
        y, ids = np.r_[Y, Y[:50]], np.r_[ids, ids[:50]]
    src = tmp / f"{name}.csv"
    if isinstance(d, str):
        src.write_text(d, encoding="utf-8")
    else:
        quote = kw.pop("quote_all", False)
        if quote:
            import csv
            d.to_csv(src, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n")
        else:
            write(d, src, **kw)
    out_path = tmp / f"{name}_pred.csv"
    try:
        out, q = predict_file(src, out_path)
    except Exception as e:                    # noqa: BLE001
        return dict(scenario=name, status="CRASH", rows=0, expected=len(y), macro_f1=np.nan,
                    note=f"{type(e).__name__}: {e}"[:120], tb=traceback.format_exc())
    written = pd.read_csv(out_path, dtype=str)
    notes = []
    if list(written.columns) != ["record_id", "predicted_label"]:
        notes.append(f"bad columns {list(written.columns)}")
    if len(written) != len(y):
        notes.append(f"{len(written)} rows for {len(y)} records")
        f1 = np.nan
    else:
        if "record_id" in (d.columns if not isinstance(d, str) else COLS) or isinstance(d, str):
            if not (written.record_id.str.strip().to_numpy() == ids).all():
                notes.append("record ids changed or reordered")
        f1 = f1_score(y, written.predicted_label.map(LABEL_TO_INT), average="macro")
    if not set(written.predicted_label.dropna()) <= set(LABELS):
        notes.append("invalid labels")
    return dict(scenario=name, status="FAIL" if notes else "ok", rows=len(written),
                expected=len(y), macro_f1=f1, note="; ".join(notes))


def main():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    train, y_train = load_labeled_data(TRAIN_CSV)
    print(f"Fitting {MODEL_NAME} on train.csv only ...")
    model = make_model().fit(train, y_train)
    with tempfile.TemporaryDirectory() as t:
        model_path = Path(t) / "train_only.joblib"
        joblib.dump({"model": model}, model_path)
        predict_module.MODEL_ARTIFACT_PATH = model_path   # score with the train-only fit
        res = pd.DataFrame([run(s, Path(t)) for s in SCENARIOS])
    base = res.loc[res.scenario == "clean", "macro_f1"].iloc[0]
    res["drop"] = base - res.macro_f1
    res.loc[(res.status == "ok") & (res["drop"] > 0.02), "status"] = "DEGRADED"
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    print(res.drop(columns="tb", errors="ignore").to_string(index=False,
                                                            float_format=lambda v: f"{v:.4f}"))
    for _, r in res[res.status == "CRASH"].iterrows():
        print(f"\n--- {r.scenario} ---\n{r.tb}")

    run_dir = EXPERIMENT_DIR / "torture_tests" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    res.drop(columns="tb", errors="ignore").to_csv(run_dir / "results.csv", index=False,
                                                    float_format="%.4f")
    ok = int((res.status == "ok").sum())
    manifest = {
        "run_id": run_id,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "torture_test_directory": str(run_dir.relative_to(EXPERIMENT_DIR.parents[1])),
        "fitted_on": "train.csv",
        "scenarios": int(len(res)),
        "scenarios_ok": ok,
        "clean_macro_f1": float(base),
        **build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV}),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    history_path = EXPERIMENT_DIR.parent / "torture_test_history.csv"
    row = pd.DataFrame([{
        "run_id": run_id, "model_version": MODEL_NAME,
        "evaluated_at_utc": manifest["evaluated_at_utc"],
        "torture_test_directory": manifest["torture_test_directory"],
        "scenarios": manifest["scenarios"], "scenarios_ok": ok,
        "clean_macro_f1": float(base),
        "worst_macro_f1": float(res.macro_f1.min()),
        "model_config_sha256": manifest["model_config_sha256"],
    }])
    if history_path.exists():
        row = pd.concat([pd.read_csv(history_path), row], ignore_index=True)
    row.to_csv(history_path, index=False)
    print(f"\n{ok}/{len(res)} scenarios ok -> {manifest['torture_test_directory']}")
    return res


if __name__ == "__main__":
    main()
