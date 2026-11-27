#!/usr/bin/env python
"""Regenerate every results table from saved predictions.

Usage (single command, all tables):

    python scripts/analyze_results.py \
        --baselines results/baseline_* --ablation results/ablation_* \
        --proposed A4 --ablation-reference A4 \
        --quality-train results/quality/quality_train.csv \
        --quality-test results/quality/quality_test.csv \
        --out results/tables

Positional directories are added to the "baselines" comparison group. Each
directory is searched recursively for ``predictions_test.csv`` (contract of
revision/SPEC_CODIGO.md section 4). A run is identified by
(label, seed); the label is ``exp_id`` with a trailing seed suffix removed
(``_s42``, ``-seed42``...), optionally renamed with ``--label-map old=new``.

Outputs in --out (CSV + LaTeX unless stated):
  checks.txt                      data validation and algebraic identities
  metrics_seed_aggregated.csv     PRIMARY: seed-mean metrics with two-level (patients x seeds) bootstrap CIs
  metrics_long.csv                single-seed (--primary-seed) metrics with Wilson/bootstrap/DeLong CIs
  metrics_by_seed.csv             point metrics per seed (CSV only)
  metrics_seed_summary.csv        mean, SD, n_seeds per label x metric (CSV only)
  table_main_<label>              per-grade metrics with 95% CI (+ macro row)
  confusion_<label>               confusion matrix (counts)
  table_overall                   overall metrics, all labels
  table_baselines                 paired tests proposed vs baselines, Holm
  table_ablation                  ablation (mean ± SD) + paired tests vs reference, Holm
  comparisons_all.csv             every paired test with H0, n, statistic, p, p_Holm; families
                                  <group>-primary/-secondary = seed-aggregated (primary analysis),
                                  <group>-seed<S>-primary/-secondary = single-seed sensitivity analysis
  comparisons_by_seed.csv         same tests repeated for each common seed (CSV only)
  table_prevalence                Se/Sp/PPV/NPV under balanced and EyePACS prevalences
  table_quality                   metrics by quality tertile (+ tests in comparisons_all)
  table_deployment                FP32/FP16/INT8 (if quantization.json exists)
  significance_summary.csv        tests significant after Holm (alpha)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import analysis as A  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.evaluation import prevalence as PV  # noqa: E402
from src.evaluation import quality as Q  # noqa: E402
from src.evaluation.statistical_tests import (TestResult, apply_holm,  # noqa: E402
                                              bootstrap_ci, mcnemar_exact)

OVERALL = [("accuracy", "Accuracy"), ("macro_sensitivity", "Macro sensitivity"),
           ("macro_specificity", "Macro specificity"), ("macro_f1", "Macro F1"),
           ("auc_macro", "Macro AUC (OvR)"), ("qwk", "QWK"), ("sens_1", "Sensitivity grade 1"),
           ("ref_sensitivity", "Referable sensitivity"), ("ref_specificity", "Referable specificity"),
           ("ref_auc", "Referable AUC")]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Statistical analysis of saved predictions")
    ap.add_argument("dirs", nargs="*", help="results/<exp_id>/ directories (baselines group)")
    ap.add_argument("--baselines", nargs="*", default=[])
    ap.add_argument("--ablation", nargs="*", default=[])
    ap.add_argument("--proposed", default=None, help="label of the proposed model")
    ap.add_argument("--ablation-reference", default=None, help="default: --proposed")
    ap.add_argument("--label-map", nargs="*", default=[], help="old=new label renames")
    ap.add_argument("--label-from", default="exp_id", choices=["exp_id", "model"])
    ap.add_argument("--out", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=2026)
    ap.add_argument("--ci-method", default="percentile", choices=["percentile", "bca"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--primary-seed", type=int, default=42,
                    help="seed of the single-seed sensitivity analysis (and of the quality strata)")
    ap.add_argument("--primary-analysis", default="seed-aggregated", choices=["seed-aggregated", "single-seed"],
                    help="seed-aggregated (default): every seed of each configuration, two-level bootstrap "
                         "(patients x seeds); single-seed: --primary-seed only (former protocol)")
    ap.add_argument("--no-per-seed", action="store_true", help="skip per-seed repeated tests")
    ap.add_argument("--quality-train", default=None)
    ap.add_argument("--quality-test", default=None)
    ap.add_argument("--quality-compare", nargs="*", default=None,
                    help="labels compared with the proposed model within quality strata (default: baselines)")
    ap.add_argument("--prevalence", nargs="*", default=[],
                    help="extra scenarios NAME=p0,p1,p2,p3,p4 (counts or proportions)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any FAIL check")
    return ap.parse_args(argv)


def short_test(name: str) -> str:
    if name.startswith("McNemar"):
        return "McNemar"
    if "DeLong" in name:
        return "DeLong" + ("*" if "cluster" in name else "")
    return "Bootstrap"


def pick_primary(runs, label, primary_seed, warn):
    seeds = sorted(s for (l, s) in runs if l == label)
    if primary_seed in seeds:
        return runs[(label, primary_seed)]
    warn.append(f"[{label}] primary seed {primary_seed} not found; using seed {seeds[0]}")
    return runs[(label, seeds[0])]


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label_map = dict(x.split("=", 1) for x in args.label_map)
    base_dirs = list(args.dirs) + list(args.baselines)
    groups = {"baselines": base_dirs, "ablation": list(args.ablation)}

    frames, group_labels = [], {}
    for g, dirs in groups.items():
        files = A.find_prediction_files(dirs, "test")
        df = A.load_predictions(files, label_map, args.label_from)
        group_labels[g] = sorted(df["label"].unique()) if len(df) else []
        frames.append(df)
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
    if df.empty:
        print("No predictions_test.csv found in the given directories; nothing to analyse.")
        return 0
    df = df.drop_duplicates(subset=["label", "seed", "image_id"])
    runs = A.split_runs(df)
    labels = sorted({l for l, _ in runs})
    proposed = args.proposed or (labels[0] if len(labels) == 1 else None)
    if proposed is not None and proposed not in labels:
        raise SystemExit(f"--proposed {proposed!r} not among labels {labels}")
    abl_ref = args.ablation_reference or proposed

    warn = []
    print(f"Labels: {labels}")
    for r in runs.values():
        warn += A.validate_run(r)
    val_files = A.find_prediction_files(base_dirs + list(args.ablation), "val")
    if val_files:
        warn += A.check_val_test_overlap(A.load_predictions(val_files, label_map, args.label_from), df)

    # ---------------- point metrics, all seeds ----------------
    seed_rows = []
    for (label, seed), r in runs.items():
        met = M.compute_all_metrics(r.y, r.pred, r.proba)
        warn += A.identity_checks(r, met)
        seed_rows += [{"label": label, "seed": seed, "metric": k, "estimate": v} for k, v in met.items() if k != "n"]
    by_seed = pd.DataFrame(seed_rows)
    by_seed.to_csv(out / "metrics_by_seed.csv", index=False)
    summary = A.aggregate_seeds(by_seed)
    summary.to_csv(out / "metrics_seed_summary.csv", index=False)

    # ---------------- primary-seed metrics with CIs ----------------
    cache = A.DesignCache(args.n_boot, args.boot_seed)
    primary = {l: pick_primary(runs, l, args.primary_seed, warn) for l in labels}
    long = pd.concat([A.evaluate_run(r, cache.get(r), args.ci_method, args.alpha) for r in primary.values()],
                     ignore_index=True)
    long.to_csv(out / "metrics_long.csv", index=False)

    # ---------------- seed-aggregated estimates (primary analysis) ----------------
    sa = None
    if args.primary_analysis == "seed-aggregated":
        try:
            sa = A.SeedAggregate(runs, cache.get(next(iter(runs.values()))), args.boot_seed)
        except ValueError as e:
            warn.append(f"FAIL seed-aggregated analysis impossible ({e}); falling back to single-seed")
    if sa is not None:
        agg = sa.summary(args.alpha)
        agg.to_csv(out / "metrics_seed_aggregated.csv", index=False)
        est_table = agg
        est_note = (f"Seed-aggregated: mean over each configuration's seeds; 95% CI from a two-level bootstrap "
                    f"(patients within grade strata x seeds, B = {args.n_boot}). Single-seed (seed {args.primary_seed}) "
                    f"estimates with Wilson CIs: metrics_long.csv.")
    else:
        est_table = long
        est_note = (f"Seed {args.primary_seed}. 95% CIs: Wilson for proportions (sensitivity, specificity, precision, "
                    f"accuracy); {args.ci_method} bootstrap resampling patients within strata (B = {args.n_boot}) "
                    f"for F1, AUC, QWK and macro averages.")

    def get(label, metric, col="estimate"):
        s = est_table[(est_table["label"] == label) & (est_table["metric"] == metric)]
        return float(s[col].iloc[0]) if len(s) and col in s and not pd.isna(s[col].iloc[0]) else np.nan

    def msd(label, metric):
        s = summary[(summary["label"] == label) & (summary["metric"] == metric)]
        return (float(s["mean"].iloc[0]), float(s["sd"].iloc[0]), int(s["n_seeds"].iloc[0])) if len(s) else (np.nan, np.nan, 0)

    for label, r in primary.items():
        rows = []
        cm = M.confusion_matrix_counts(r.y, r.pred)
        for k in range(M.NUM_CLASSES):
            rows.append({"Grade": f"{k} ({A.CLASS_NAMES[k]})", "n": int(cm[k].sum()),
                         **{name: A.fmt_ci(get(label, f"{m}_{k}"), get(label, f"{m}_{k}", "ci_low"),
                                           get(label, f"{m}_{k}", "ci_high"))
                            for m, name in (("sens", "Sensitivity"), ("spec", "Specificity"),
                                            ("prec", "Precision"), ("f1", "F1"), ("auc", "AUC (OvR)"))}})
        rows.append({"Grade": "Macro", "n": int(cm.sum()),
                     **{name: A.fmt_ci(get(label, m), get(label, m, "ci_low"), get(label, m, "ci_high"))
                        for m, name in (("macro_sensitivity", "Sensitivity"), ("macro_specificity", "Specificity"),
                                        ("macro_precision", "Precision"), ("macro_f1", "F1"),
                                        ("auc_macro", "AUC (OvR)"))}})
        tab = pd.DataFrame(rows)
        notes = (f"n = {len(r.y)} images from {r.df['patient_id'].nunique()} patients; "
                 f"seeds {' '.join(map(str, sa.seeds(label))) if sa is not None else r.seed}. "
                 f"Accuracy {A.fmt_ci(get(label,'accuracy'), get(label,'accuracy','ci_low'), get(label,'accuracy','ci_high'))}; "
                 f"QWK {A.fmt_ci(get(label,'qwk'), get(label,'qwk','ci_low'), get(label,'qwk','ci_high'))}; "
                 f"referable DR (grade ≥ 2) sensitivity {A.fmt_ci(get(label,'ref_sensitivity'), get(label,'ref_sensitivity','ci_low'), get(label,'ref_sensitivity','ci_high'))}, "
                 f"specificity {A.fmt_ci(get(label,'ref_specificity'), get(label,'ref_specificity','ci_low'), get(label,'ref_specificity','ci_high'))}. "
                 + est_note)
        A.write_table(tab, out, f"table_main_{label}", f"Per-grade test performance of {label}", notes)
        cmdf = pd.DataFrame(cm, columns=[f"Pred {k}" for k in range(M.NUM_CLASSES)])
        cmdf.insert(0, "True grade", [f"{k} ({A.CLASS_NAMES[k]})" for k in range(M.NUM_CLASSES)])
        A.write_table(cmdf, out, f"confusion_{label}", f"Confusion matrix (counts) of {label}, seed {r.seed}",
                      "Rows: reference grade; columns: predicted grade.")
        (out / f"table2_{label}.tex").write_text(
            (out / f"table_main_{label}.tex").read_text(encoding="utf-8") + "\n" +
            (out / f"confusion_{label}.tex").read_text(encoding="utf-8"), encoding="utf-8")

    ov = []
    for label in labels:
        row = {"Model": label, "Seeds": msd(label, "accuracy")[2]}
        for m, name in OVERALL:
            row[name] = A.fmt_ci(get(label, m), get(label, m, "ci_low"), get(label, m, "ci_high"))
            mean, sd, _ = msd(label, m)
            row[f"{name} (mean ± SD)"] = A.fmt_msd(mean, sd)
        ov.append(row)
    ovdf = pd.DataFrame(ov)
    latex_cols = ["Model", "Seeds"] + [c for c in ovdf.columns if c.endswith("(mean ± SD)")][:6]
    A.write_table(ovdf, out, "table_overall", "Overall test performance (mean ± SD across seeds)",
                  f"Estimates with 95% CI are in the CSV ({est_note}) SD uses ddof = 1.", latex_df=ovdf[latex_cols])

    # ---------------- paired comparisons ----------------
    tests, tests_by_seed = [], []

    def run_family(ref_label, comps, fam):
        if ref_label is None:
            return
        for c in comps:
            if c == ref_label or c not in labels:
                continue
            a, b, w = A.align_runs(primary[ref_label], primary[c])
            warn.extend(w)
            design = cache.get(a)
            if sa is not None:  # primary: seed-aggregated; single seed kept as a sensitivity analysis
                tests.extend(sa.compare(ref_label, c, f"{fam}-primary", f"{fam}-secondary", args.alpha))
                tests.extend(A.compare_runs(a, b, design, f"{fam}-seed{args.primary_seed}-primary",
                                            f"{fam}-seed{args.primary_seed}-secondary", args.alpha))
            else:
                tests.extend(A.compare_runs(a, b, design, f"{fam}-primary", f"{fam}-secondary", args.alpha))
            if not args.no_per_seed:
                common = sorted({s for (l, s) in runs if l == ref_label} & {s for (l, s) in runs if l == c})
                for s in common:
                    a2, b2, _ = A.align_runs(runs[(ref_label, s)], runs[(c, s)])
                    rs = A.compare_runs(a2, b2, cache.get(a2), f"{fam}-primary-seed{s}", None, args.alpha)
                    for t in rs:
                        t.extra["seed"] = s
                    tests_by_seed.extend(rs)

    base_labels = group_labels["baselines"]
    run_family(proposed, base_labels, "baselines")
    run_family(abl_ref, group_labels["ablation"], "ablation")

    # ---------------- quality ----------------
    qual_df = None
    if args.quality_test or args.quality_train:
        if not (args.quality_train and args.quality_test):
            warn.append("Quality: both --quality-train and --quality-test are required "
                        "(tertile cut-points must come from train); quality table skipped")
        else:
            qtr = pd.read_csv(args.quality_train)
            qte = pd.read_csv(args.quality_test)
            thr = Q.tercile_thresholds(qtr)
            comps = args.quality_compare if args.quality_compare is not None else base_labels
            qual_df, qtests, missing = A.quality_analysis(primary, qte, thr, proposed, comps, args.alpha)
            if missing:
                warn.append(f"Quality: {missing} test images lack quality measures")
            tests.extend(qtests)
            pd.DataFrame([{"metric": m, "q1_train": a, "q2_train": b, "n_train": int(qtr[m].notna().sum())}
                          for m, (a, b) in thr.items()]).to_csv(out / "quality_thresholds.csv", index=False)

    apply_holm(tests)
    apply_holm(tests_by_seed)
    comp = pd.DataFrame([t.to_dict() for t in tests])
    if len(comp):
        comp["significant_holm"] = comp["p_adjusted"] < args.alpha
        comp.to_csv(out / "comparisons_all.csv", index=False)
    if tests_by_seed:
        cbs = pd.DataFrame([t.to_dict() for t in tests_by_seed])
        cbs["significant_holm"] = cbs["p_adjusted"] < args.alpha
        cbs.to_csv(out / "comparisons_by_seed.csv", index=False)
        (cbs.groupby(["group_a", "group_b", "endpoint"])
            .agg(n_seeds=("p_value", "size"), n_significant_holm=("significant_holm", "sum"),
                 mean_difference=("difference", "mean"), sd_difference=("difference", "std"))
            .reset_index().to_csv(out / "comparisons_by_seed_summary.csv", index=False))

    def compact(fam_prefix):
        if comp.empty:
            return pd.DataFrame()
        c = comp[comp["family"].str.startswith(fam_prefix)]
        return pd.DataFrame({
            "Comparison": c["group_a"] + " vs " + c["group_b"], "Endpoint": c["endpoint"],
            "Family": c["family"], "n": c["n_images"],
            "A": c["estimate_a"].map(A.fmt), "B": c["estimate_b"].map(A.fmt),
            "Δ (A−B) [95% CI]": [A.fmt_ci(d, l, h) for d, l, h in zip(c["difference"], c["ci_low"], c["ci_high"])],
            "Test": c["test"].map(short_test), "Statistic": c["statistic"].map(lambda x: A.fmt(x, 2)),
            "p": c["p_value"].map(A.fmt_p), "p (Holm)": c["p_adjusted"].map(A.fmt_p)})

    note_tests = ((f"Seed-aggregated comparison: Δ = difference of seed-mean metrics; CI and p from a two-level bootstrap "
                   f"(patients within grade strata, identical for both models, x seeds resampled per model; B = {args.n_boot}). "
                   f"Holm-Bonferroni within each family. The single-seed analysis (seed {args.primary_seed}; McNemar/DeLong) "
                   f"is in comparisons_all.csv as a sensitivity analysis.") if sa is not None else (
                  f"Same test images for both models. Δ CIs: paired {('patient-' if any(d.has_clusters for d in cache._c.values()) else '')}"
                  f"stratified bootstrap (B = {args.n_boot}). Holm-Bonferroni within each family (primary endpoints; secondary endpoints). "
                  f"Primary seed {args.primary_seed}. McNemar: exact binomial test on discordant pairs "
                  f"(sensitivity endpoints restricted to images of that grade); DeLong: paired DeLong z-test "
                  f"(* cluster-robust variance, patients with two eyes); Bootstrap: paired bootstrap p-value. "
                  f"Statistic: min(b, c) for McNemar, z for DeLong."))
    tb = compact("baselines")
    if len(tb):
        A.write_table(tb, out, "table_baselines", f"Paired comparison of {proposed} with baselines", note_tests,
                      latex_df=tb[tb["Family"] == "baselines-primary"].drop(columns=["Family"]))
    ta = compact("ablation")
    if len(ta):
        A.write_table(ta, out, "table_ablation_tests", f"Paired comparison of {abl_ref} with ablation variants",
                      note_tests, latex_df=ta[ta["Family"] == "ablation-primary"].drop(columns=["Family"]))
    if group_labels["ablation"]:
        rows = []
        for l in group_labels["ablation"]:
            row = {"Variant": l, "Seeds": msd(l, "accuracy")[2]}
            for m, name in OVERALL[:7]:
                row[name] = A.fmt_msd(*msd(l, m)[:2])
            if len(comp) and l != abl_ref:
                for ep in A.PRIMARY_ENDPOINTS:
                    s = comp[(comp["family"] == "ablation-primary") & (comp["group_b"] == l) & (comp["endpoint"] == ep)]
                    row[f"p_Holm {ep} vs {abl_ref}"] = A.fmt_p(float(s["p_adjusted"].iloc[0])) if len(s) else "--"
            rows.append(row)
        A.write_table(pd.DataFrame(rows).fillna("--"), out, "table_ablation", "Factorial ablation (mean ± SD across seeds)",
                      (f"p-values: seed-aggregated two-level bootstrap of {abl_ref} vs each variant"
                       if sa is not None else f"p-values: paired tests of {abl_ref} vs each variant on seed {args.primary_seed}")
                      + ", Holm-adjusted within the ablation family.")

    # ---------------- prevalence ----------------
    scen = dict(PV.DEFAULT_SCENARIOS)
    for s in args.prevalence:
        name, vals = s.split("=", 1)
        scen[name] = PV.parse_prior(vals)
    prow = []
    for label, r in primary.items():
        res = bootstrap_ci(PV.prevalence_table_fn(r.y, r.pred, scen), cache.get(r), args.alpha, args.ci_method)
        for key, v in res.items():
            sname, task, metric = key.split("|")
            prow.append({"label": label, "scenario": sname, "task": task, "metric": metric, **v})
        cm = M.confusion_matrix_counts(r.y, r.pred)
        for task, (pos, _) in PV.BINARY_TASKS.items():
            rb = PV.reweighted_binary_metrics(cm, PV.DEFAULT_SCENARIOS["balanced_test"], pos)
            for prev in (0.02, 0.05, 0.10, 0.20, 0.30):
                ppv, npv = PV.bayes_ppv_npv(rb["sensitivity"], rb["specificity"], prev)
                prow += [{"label": label, "scenario": f"bayes_two_class_prev{prev:.2f}", "task": task,
                          "metric": "ppv", "estimate": ppv},
                         {"label": label, "scenario": f"bayes_two_class_prev{prev:.2f}", "task": task,
                          "metric": "npv", "estimate": npv}]
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "prevalence_long.csv", index=False)
    pt = pdf[pdf["scenario"].isin(scen.keys())].copy()
    pt["value"] = [A.fmt(e) if m == "prevalence" else A.fmt_ci(e, l, h)
                   for e, l, h, m in zip(pt["estimate"], pt["ci_low"], pt["ci_high"], pt["metric"])]
    piv = pt.pivot_table(index=["label", "scenario", "task"], columns="metric", values="value", aggfunc="first").reset_index()
    piv = piv[["label", "scenario", "task", "prevalence", "sensitivity", "specificity", "ppv", "npv"]]
    A.write_table(piv, out, "table_prevalence", "Predictive values under balanced-test and screening prevalences",
                  "Class-conditional reweighting of the test confusion matrix to the target grade distribution "
                  "(EyePACS 2015: 25,810/2,443/5,292/873/708 of 35,126 images). Positive call: predicted grade 1 "
                  "(mild vs rest) or predicted grade ≥ 2 (referable). CIs: patient-stratified bootstrap with the target prevalence fixed.")

    # ---------------- quality table ----------------
    if qual_df is not None and len(qual_df):
        qt = pd.DataFrame({
            "Model": qual_df["label"], "Measure": qual_df["quality_metric"], "Tertile": qual_df["stratum"],
            "n": qual_df["n_images"],
            "Accuracy": [A.fmt_ci(*x) for x in zip(qual_df["accuracy"], qual_df["accuracy_low"], qual_df["accuracy_high"])],
            "n grade 1": qual_df["n_grade1"],
            "Sens. grade 1": [A.fmt_ci(*x) for x in zip(qual_df["sens_1"], qual_df["sens_1_low"], qual_df["sens_1_high"])],
            "Referable sens.": [A.fmt_ci(*x) for x in zip(qual_df["ref_sensitivity"], qual_df["ref_sensitivity_low"], qual_df["ref_sensitivity_high"])]})
        qual_df.to_csv(out / "quality_long.csv", index=False)
        A.write_table(qt, out, "table_quality", "Performance by image-quality tertile (cut-points from the training split)",
                      "Wilson 95% CIs. Paired McNemar tests between models within each tertile are in comparisons_all.csv "
                      "(family 'quality', Holm-adjusted).")

    # ---------------- deployment ----------------
    dep_rows, dep_tests = [], []
    # an experiment dir can be reached from several roots (e.g. A4_s42 as baseline and as ablation): scan once
    qjsons = sorted({qj.resolve() for d in base_dirs + list(args.ablation) for qj in Path(d).rglob("quantization.json")})
    for qj in qjsons:
        qdf = A.read_quantization(qj)
        qdf.insert(0, "source", str(qj.parent))
        dep_rows.append(qdf)
        # reference = true-FP32 inference from the same benchmark pipeline; predictions_test.csv comes from the
        # training-time evaluation under AMP (mixed FP16), which differs slightly from pure FP32
        ref_file = qj.parent / "predictions_test_fp32.csv"
        if not ref_file.exists():
            ref_file = qj.parent / "predictions_test.csv"
        if ref_file.exists():
            ref = A.split_runs(A.load_predictions([ref_file], label_map, args.label_from))
            ref = next(iter(ref.values()))
            base = ref.label
            ref = A.Run(f"{base}[{'fp32' if ref_file.stem.endswith('_fp32') else 'amp'}]", ref.seed, ref.df)
            for vf in sorted(qj.parent.glob("predictions_test_*.csv")):
                if vf.resolve() == ref_file.resolve():
                    continue
                v = next(iter(A.split_runs(A.load_predictions([vf], label_map, args.label_from)).values()))
                v = A.Run(f"{base}[{vf.stem.split('predictions_test_')[-1]}]", v.seed, v.df)
                a, b, _ = A.align_runs(v, ref)
                mc = mcnemar_exact(a.pred == a.y, b.pred == b.y)
                agree = float(np.mean(a.pred == b.pred))
                dep_tests.append(TestResult(test="McNemar exact (binomial)", endpoint="accuracy",
                                            h0="Quantised and FP32 models have equal accuracy",
                                            group_a=a.label, group_b=ref.label, n_images=len(a.y),
                                            n_patients=int(a.df["patient_id"].nunique()),
                                            estimate_a=mc["acc_a"], estimate_b=mc["acc_b"],
                                            difference=mc["acc_a"] - mc["acc_b"], statistic=mc["statistic"],
                                            p_value=mc["p_value"], family="deployment",
                                            extra={"prediction_agreement": agree, "b": mc["b"], "c": mc["c"]}))
    if dep_rows:
        dep = pd.concat(dep_rows, ignore_index=True)
        A.write_table(dep.astype(str), out, "table_deployment", "Deployment: precision variants",
                      "Values as recorded in quantization.json by scripts/quantize_benchmark.py.")
    if dep_tests:
        apply_holm(dep_tests)
        pd.DataFrame([t.to_dict() for t in dep_tests]).to_csv(out / "deployment_tests.csv", index=False)
        tests.extend(dep_tests)

    # ---------------- summary ----------------
    allt = pd.DataFrame([t.to_dict() for t in tests])
    if len(allt):
        allt["significant_holm"] = allt["p_adjusted"] < args.alpha
        allt.sort_values(["family", "p_adjusted"]).to_csv(out / "significance_summary.csv", index=False)
        print("\nPaired tests (Holm-adjusted within family):")
        for _, t in allt.sort_values(["family", "p_adjusted"]).iterrows():
            flag = "SIGNIFICANT" if t["significant_holm"] else "not significant"
            print(f"  [{t['family']}] {t['group_a']} vs {t['group_b']} | {t['endpoint']}: "
                  f"diff={t['difference']:+.4f} p={A.fmt_p(t['p_value'])} p_holm={A.fmt_p(t['p_adjusted'])} -> {flag}")

    fails = [w for w in warn if "FAIL" in w]
    (out / "checks.txt").write_text("\n".join(warn) + ("\n" if warn else "") +
                                    f"\n{len(fails)} FAIL, {len(warn) - len(fails)} other messages\n", encoding="utf-8")
    for w in warn:
        print("CHECK:", w)
    print(f"\nTables written to {out}")
    return 1 if (args.strict and fails) else 0


if __name__ == "__main__":
    sys.exit(main())
