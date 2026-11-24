#!/usr/bin/env python
"""Failure-case figure: false negatives of grade 1 and the confusions 1<->0 and 3<->4.

    python scripts/failure_cases.py --exp-dir results/A4_s42 [--n-per-row 4]
        [--pairs 1-0 0-1 3-4 4-3 | --pairs auto --n-confusions 3]

Rows: grade-1 false negatives (true 1, predicted != 1), then one row per
(true-predicted) pair in --pairs (default: the PLAN's 1->0, 0->1, 3->4, 4->3);
``--pairs auto`` uses the --n-confusions most frequent off-diagonal pairs instead.

Reads <exp>/predictions_test.csv (selection is fully determined by the saved
predictions: within each category, the cases with the highest probability of
the wrong class), computes Grad-CAM for them and writes
<exp>/failure_cases/{failure_cases.png, failure_cases.pdf, failure_cases.csv}.
"""
import argparse

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _exp import load_experiment  # noqa: E402
from gradcam import explain  # noqa: E402
from src.data.dataset import build_dataset  # noqa: E402
from src.data.io import read_rgb  # noqa: E402


def select_cases(pred: pd.DataFrame, n_per_row: int, n_confusions: int,
                 pairs=("1-0", "0-1", "3-4", "4-3")) -> list[tuple[str, pd.DataFrame]]:
    pred = pred.copy()
    pred["p_pred"] = pred.apply(lambda r: r[f"prob_{int(r['pred'])}"], axis=1)
    rows = []
    fn1 = pred[(pred["grade"] == 1) & (pred["pred"] != 1)].sort_values("p_pred", ascending=False)
    rows.append((f"Grade 1 false negatives ({len(fn1)} in test)", fn1.head(n_per_row)))
    wrong = pred[pred["grade"] != pred["pred"]]
    counts = wrong.groupby(["grade", "pred"]).size().sort_values(ascending=False)
    if list(pairs) == ["auto"]:
        chosen = list(counts.head(n_confusions).index)
    else:
        chosen = [tuple(int(v) for v in pr.split("-")) for pr in pairs]
    for t, p in chosen:
        cnt = int(counts.get((t, p), 0))
        sub = wrong[(wrong["grade"] == t) & (wrong["pred"] == p)].sort_values("p_pred", ascending=False)
        rows.append((f"True {t} -> predicted {p} ({cnt} in test)", sub.head(n_per_row)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--n-per-row", type=int, default=4)
    ap.add_argument("--n-confusions", type=int, default=3, help="with --pairs auto")
    ap.add_argument("--pairs", nargs="+", default=["1-0", "0-1", "3-4", "4-3"],
                    help="true-pred pairs, or 'auto' for the most frequent")
    ap.add_argument("--target-layer", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    exp, cfg, model, _, dev = load_experiment(a.exp_dir, a.device)
    pred = pd.read_csv(exp / "predictions_test.csv", dtype={"image_id": str})
    ds = build_dataset(cfg, "test", _bootstrap.ROOT, train=False)
    rows = select_cases(pred, a.n_per_row, a.n_confusions, a.pairs)
    out = exp / "failure_cases"
    layer = a.target_layer or model.gradcam_layer
    n_rows, n_cols = len(rows), a.n_per_row
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.4 * n_rows), squeeze=False)
    records = []
    for r, (title, sub) in enumerate(rows):
        idx = list(ds.df.index[ds.df["image_id"].isin(sub["image_id"])])
        summ = explain(model, ds, dev, idx, layer, out / "cams", cls="pred")
        for c in range(n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(sub):
                continue
            iid = sub.iloc[c]["image_id"]
            panel = read_rgb(out / "cams" / f"{iid}.png")
            w = panel.shape[1] // 2
            ax.imshow(panel[:, w:])
            s = sub.iloc[c]
            ax.set_title(f"{iid}\ntrue {int(s['grade'])}, pred {int(s['pred'])} (p={s['p_pred']:.2f})", fontsize=7)
            records.append({"category": title, "image_id": iid, "grade": int(s["grade"]),
                            "pred": int(s["pred"]), "p_pred": float(s["p_pred"])})
        axes[r, 0].text(-0.05, 0.5, title, transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=8)
    fig.suptitle(f"{cfg.exp_id}: Grad-CAM ({layer}) on test failure cases", fontsize=9)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "failure_cases.png", dpi=200)
    fig.savefig(out / "failure_cases.pdf")
    pd.DataFrame(records).to_csv(out / "failure_cases.csv", index=False, lineterminator="\n")
    print(f"failure-case figure -> {out / 'failure_cases.png'} ({len(records)} cases)")


if __name__ == "__main__":
    main()
