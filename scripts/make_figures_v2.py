#!/usr/bin/env python
"""Manuscript figures (v2) from the saved analysis tables. Nothing is typed by hand.

    python scripts/make_figures_v2.py --tables <tier2 tables dir> \
        --loc results/localization_idrid/tables --maps <dir with maps/ and masks/> \
        --idrid-root "<IDRiD A. Segmentation>" --out <figures dir>

Figures (PNG 300 dpi + PDF):
  fig_accuracy_vs_localisation  internal QWK (seed-aggregated, 95% CI) vs lesion AUROC on IDRiD
  fig_od_energy                 optic-disc energy ratio of the DR Grad-CAM, per configuration
  fig_forest                    A4 minus comparator, seed-aggregated (internal and external QWK, lesion AUROC)
  fig_seed_variability          per-seed QWK, internal and external
  fig_gallery                   Grad-CAM on IDRiD images at the 25th/50th/75th percentile of A4 lesion AUROC
                                (selection rule fixed in the script; images must not be redistributed outside the paper)
  fig_pipeline                  study overview (preprocessing, disc side, prior and control priors, APA module, evaluations)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# display names: backbones named by architecture (they are not reimplementations of the published methods)
NAMES = {
    "A4": "B3 + APA (proposed)", "A0": "B3, no attention", "A1": "B3 + attention, no prior",
    "A2": "B3 + APA, injection only", "A3": "B3 + APA, alignment only", "A5": "B3 + centred prior",
    "A6": "B3 + mirrored prior", "EfficientNetB3Plain": "EfficientNet-B3 (own tuning)",
    "AGCNNMedical": "ResNet-50 + APA", "MARRNetMedical": "EfficientNet-B2 + APA",
    "CAMCLMedical": "DenseNet-121 + APA", "DRFNetBaseline": "ResNet-34",
}
ABLATION = ["A4", "A0", "A1", "A2", "A3", "A5", "A6"]
WITH_PRIOR = ["AGCNNMedical", "MARRNetMedical", "CAMCLMedical"]
NO_PRIOR = ["EfficientNetB3Plain", "DRFNetBaseline"]
CONFIGS = ABLATION + WITH_PRIOR + NO_PRIOR
# categorical slots 1-3 of the reference palette (validated all-pairs, light mode) + redundant marker shapes
GROUP = {**{c: ("EfficientNet-B3 ablation variants", "#2a78d6", "o") for c in ABLATION},
         **{c: ("Other backbones + APA", "#eb6834", "s") for c in WITH_PRIOR},
         **{c: ("Backbones without attention/prior", "#1baf7a", "^") for c in NO_PRIOR}}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.family": "DejaVu Sans",
                     "savefig.dpi": 300, "legend.frameon": False})


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def agg(tables: Path, sub: str = ".") -> pd.DataFrame:
    return pd.read_csv(tables / sub / "metrics_seed_aggregated.csv").set_index(["label", "metric"])


def loc_summary(loc: Path) -> pd.DataFrame:
    s = pd.read_csv(loc / "localization_summary.csv")
    return s[s["map"] == "gradcam_dr"].set_index("config")


def group_legend(ax, loc="lower left"):
    seen = {}
    for c in CONFIGS:
        g, col, m = GROUP[c]
        seen.setdefault(g, (col, m))
    hs = [plt.Line2D([], [], ls="", marker=m, color=col, ms=6, label=g) for g, (col, m) in seen.items()]
    ax.legend(handles=hs, loc=loc, fontsize=7)


# label placement (points) for the scatter; ablation variants other than A4/A0 stay unlabelled (legend group)
LABEL_OFFSETS = {"A4": ((-30, 22), "right"), "A0": ((7, 4), "left"), "EfficientNetB3Plain": ((7, 3), "left"),
                 "AGCNNMedical": ((-8, -11), "right"), "MARRNetMedical": ((7, 3), "left"),
                 "DRFNetBaseline": ((7, 4), "left"), "CAMCLMedical": ((7, -10), "left")}


def fig_accuracy_vs_localisation(tables, loc, out):
    a, l = agg(tables), loc_summary(loc)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for c in CONFIGS:
        g, col, m = GROUP[c]
        x, xl, xh = (a.loc[(c, "qwk"), k] for k in ("estimate", "ci_low", "ci_high"))
        y, yl, yh = (l.loc[c, k] for k in ("auroc_lesions", "auroc_lesions_lo", "auroc_lesions_hi"))
        ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt=m, color=col, ms=6,
                    elinewidth=0.8, capsize=0, mec="white", mew=1.0, zorder=3)
        if c in LABEL_OFFSETS:
            (dx, dy), ha = LABEL_OFFSETS[c]
            ax.annotate(NAMES[c], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                        ha=ha, zorder=4, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if c == "A4" else None)
        if c == "A4":  # emphasise the proposed model: ring around its marker
            ax.plot(x, y, "o", ms=11, mfc="none", mec=INK, mew=1.0, zorder=4)
    ax.set_xlabel("Internal test QWK (EyePACS), seed-aggregated, 95% CI")
    ax.set_ylabel("Lesion AUROC of DR Grad-CAM (IDRiD), 95% CI")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[0], 0.505, " chance", fontsize=7, color=INK2, va="bottom")
    group_legend(ax, "lower right")
    ax.get_legend().set_bbox_to_anchor((1.0, 0.08))
    save(fig, out, "fig_accuracy_vs_localisation")


def fig_od_energy(loc, out):
    s = pd.read_csv(loc / "localization_summary.csv")
    g = s[s["map"] == "gradcam_dr"].set_index("config")
    ref = s[s["config"] == "prior_anatomical"].iloc[0]
    order = sorted(CONFIGS, key=lambda c: g.loc[c, "energy_OD"])
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for i, c in enumerate(order):
        _, col, m = GROUP[c]
        e, lo, hi = g.loc[c, "energy_OD"], g.loc[c, "energy_OD_lo"], g.loc[c, "energy_OD_hi"]
        ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt=m, color=col, ms=6, elinewidth=0.8, mec="white", mew=1.0)
    ax.set_yticks(range(len(order)), [NAMES[c] for c in order])
    ax.axvline(1.0, color=INK2, lw=0.8, ls=":")
    ax.text(1.0, len(order) - 0.4, " chance (uniform map)", fontsize=7, color=INK2)
    ax.axvline(ref["energy_OD"], color=INK2, lw=0.8, ls="--")
    ax.text(ref["energy_OD"] - 0.03, len(order) - 1.4, f"anatomical prior alone ({ref['energy_OD']:.2f})",
            fontsize=7, color=INK2, ha="right")
    ax.set_xlabel("Optic-disc energy ratio of DR Grad-CAM on IDRiD (mean, 95% CI)")
    ax.grid(axis="y", visible=False)
    group_legend(ax, "lower right")
    save(fig, out, "fig_od_energy")


def fig_forest(tables, loc, out):
    panels = []
    for sub, title in ((".", "Internal test (EyePACS): QWK"), ("external", "External test (APTOS 2019): QWK")):
        c = pd.read_csv(tables / sub / "comparisons_all.csv")
        c = c[c["family"].isin(["ablation-primary", "baselines-primary"]) & (c["endpoint"] == "qwk")]
        c = c[c["group_b"].isin(CONFIGS)].drop_duplicates("group_b").set_index("group_b")
        panels.append((title, c["difference"], c["ci_low"], c["ci_high"], c["significant_holm"]))
    t = pd.read_csv(loc / "localization_tests.csv")
    t = t[t["family"].str.endswith("primary")].set_index("group_b")
    panels.append(("Lesion localisation (IDRiD): AUROC", t["mean_diff"], t["ci_low"], t["ci_high"],
                   t["significant_holm"].astype(str) == "True"))
    comps = [c for c in CONFIGS if c != "A4"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    for ax, (title, d, lo, hi, sig) in zip(axes, panels):
        for i, c in enumerate(comps):
            if c not in d.index:
                continue
            _, col, m = GROUP[c]
            filled = bool(sig.loc[c])
            ax.errorbar(d.loc[c], i, xerr=[[d.loc[c] - lo.loc[c]], [hi.loc[c] - d.loc[c]]], fmt=m, ms=5,
                        color=col, mfc=col if filled else "white", mec=col, elinewidth=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Δ (proposed − comparator)")
    axes[0].set_yticks(range(len(comps)), [NAMES[c] for c in comps])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.02, "Filled marker: significant after Holm correction within its family. QWK: seed-aggregated "
             "two-level bootstrap; AUROC: Wilcoxon on seed-averaged per-image values, bootstrap CI.",
             fontsize=6.5, color=INK2)
    save(fig, out, "fig_forest")


def fig_seed_variability(tables, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, (sub, title) in zip(axes, ((".", "Internal test (EyePACS)"), ("external", "External test (APTOS 2019)"))):
        b = pd.read_csv(tables / sub / "metrics_by_seed.csv")
        b = b[b["metric"] == "qwk"]
        for i, c in enumerate(CONFIGS):
            v = b[b["label"] == c]["estimate"].to_numpy()
            if len(v) == 0:
                continue
            _, col, m = GROUP[c]
            ax.plot(v, np.full(len(v), i), m, color=col, ms=5, mec="white", mew=0.8, ls="")
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.2)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("QWK per training seed (bar: mean)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(CONFIGS)), [NAMES[c] for c in CONFIGS])
    axes[0].invert_yaxis()
    save(fig, out, "fig_seed_variability")


GALLERY_QUANTILES = (0.25, 0.50, 0.75)


def gallery_images(per_image_csv: Path, quantiles=GALLERY_QUANTILES) -> list[str]:
    """Selection rule (fixed): sort the 81 IDRiD images by the per-image lesion AUROC of the proposed model's
    DR Grad-CAM (seed 42) and take the image at rank round(q * (n - 1)) for each quantile q."""
    d = pd.read_csv(per_image_csv)
    d = d[d["map"] == "gradcam_dr"].sort_values("auroc_lesions", kind="stable").reset_index(drop=True)
    return [str(d.loc[int(round(q * (len(d) - 1))), "image_id"]) for q in quantiles]


def fig_gallery(maps: Path, idrid_root: Path, out: Path, image_ids):
    import cv2

    from src.data.io import crop_and_resize, fov_bbox
    models = ["A4_s42", "A0_s42", "EfficientNetB3Plain_s42", "MARRNetMedical_s42", "CAMCLMedical_s42"]
    man = pd.read_csv(ROOT / "data/local/idrid/manifest.csv").set_index("image_id")
    fig, axes = plt.subplots(len(image_ids), len(models) + 1, figsize=(7.2, 3.2),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    for r, iid in enumerate(image_ids):
        raw = cv2.imdecode(np.fromfile(str(idrid_root / man.loc[iid, "rel_path"]), np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        img = crop_and_resize(raw, (708, 1024), bbox=fov_bbox(raw))
        mk = np.load(ROOT / "data/local/idrid/masks" / f"{iid}.npz")  # masks_id recorded in meta.json
        les, od = mk["lesions"].astype(np.uint8), mk["OD"].astype(np.uint8)
        base = img.copy()
        for m, col in ((les, (255, 255, 0)), (od, (255, 255, 255))):
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(base, cs, -1, col, 2)
        axes[r, 0].imshow(base)
        for k, e in enumerate(models):
            cam = np.load(maps / "maps" / e / f"{iid}_gradcam_dr.npy").astype(np.float32)
            heat = plt.get_cmap("magma")(np.clip(cam, 0, 1))[..., :3]
            axes[r, k + 1].imshow((0.55 * heat + 0.45 * img / 255.0).clip(0, 1))
            cs, _ = cv2.findContours(od, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            axes[r, k + 1].contour(od, levels=[0.5], colors="white", linewidths=0.6)
        axes[r, 0].set_ylabel(iid.replace("_", " "), fontsize=7, color=INK)
    titles = ["Image; lesions (yellow),\noptic disc (white)"] + [
        NAMES[m.rsplit("_s", 1)[0]].replace(" + ", "\n+ ").replace(", ", ",\n").replace(" (", "\n(") for m in models]
    for k, t in enumerate(titles):
        axes[0, k].set_title(t, fontsize=6.5, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.125, 0.06, "Rows: IDRiD images at the 25th, 50th and 75th percentile of the proposed model's lesion "
             "AUROC (seed 42).\nGrad-CAM for the most probable DR grade (1-4); white contour: optic disc. "
             "IDRiD (Porwal et al., 2018), CC BY 4.0.", fontsize=6, color=INK2)
    save(fig, out, "fig_gallery")


def _box(ax, x, y, w, h, text, fc="#f4f3ef", ec=INK2, fs=5.8, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.7, transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", transform=ax.transAxes, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, text=None, fs=6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.03, text, ha="center", va="bottom", fontsize=fs, color=INK2,
                transform=ax.transAxes)


def fig_pipeline(idrid_root: Path, out: Path, image_id: str):
    """Study overview: preprocessing + disc side, the prior (and the two control priors), the APA module, evaluations.
    The example is an IDRiD image (CC BY 4.0); the prior maps are generated by the training code itself."""
    import cv2

    from src.anatomical_maps.gaussian_generator import build_prior, disc_center
    from src.data.disc_side import estimate_disc_side_v2
    from src.data.io import crop_and_resize, fov_bbox
    man = pd.read_csv(ROOT / "data/local/idrid/manifest.csv").set_index("image_id")
    raw = cv2.imdecode(np.fromfile(str(idrid_root / man.loc[image_id, "rel_path"]), np.uint8), cv2.IMREAD_COLOR)
    raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    side, _ = estimate_disc_side_v2(raw)          # applied to the raw image, as in training
    H, W = 708, 1024
    img = crop_and_resize(raw, (H, W), bbox=fov_bbox(raw))
    priors = {"anatomical": build_prior("anatomical", H, W, side),
              "centred": build_prior("centered_gaussian", H, W, side),
              "mirrored": build_prior("mirrored", H, W, side)}

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], width_ratios=[1.25, 1.25, 0.8, 0.8],
                          hspace=0.12, wspace=0.08)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img)
    dx, dy = disc_center(H, W, side)
    ax.annotate("", xy=(dx, dy), xytext=(dx, dy - 230), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.0))
    ax.set_title(f"(a) Field-of-view crop, {W}$\\times${H};\ndisc side from the image: {side}", fontsize=7, color=INK)
    titles = {"anatomical": "(b) Anatomical prior $P$\n(macula + disc + vessel fan)",
              "centred": "(c) Control: centred\nGaussian (A5)", "mirrored": "Control: mirrored\nprior (A6)"}
    for k, (name, m) in enumerate(priors.items()):
        a = fig.add_subplot(gs[0, k + 1]); a.imshow(m, cmap="magma", vmin=0, vmax=1)
        a.set_title(titles[name], fontsize=7, color=INK)
    for a in fig.axes:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)

    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    ax.text(0.0, 1.0, "(d) APA module, after EfficientNet-B3 blocks 4, 9 and 14", fontsize=7, color=INK,
            transform=ax.transAxes, va="top")
    blue, orange = "#e3eefb", "#fde9dd"
    _box(ax, 0.00, 0.41, 0.06, 0.18, "Features\n$F$", fc="white")
    _box(ax, 0.09, 0.63, 0.15, 0.20, "Spatial map $A_s$\n(conv + depthwise)", fc=blue)
    _box(ax, 0.09, 0.17, 0.15, 0.20, "Channel map $A_c$\n(pooling + 2 FC)", fc=blue)
    _box(ax, 0.28, 0.41, 0.14, 0.18, "$M=\\alpha A_s$\n$+\\,(1-\\alpha)A_c$", fc=blue)
    _box(ax, 0.28, 0.00, 0.14, 0.18, "Prior $P_{\\downarrow}$\n(resized to $h\\times w$)", fc=orange)
    _box(ax, 0.46, 0.41, 0.15, 0.18, "Prior injection\n$A=\\gamma\\,(M\\odot P_{\\downarrow})$\n$+\\,(1-\\gamma)$",
         fc=orange)
    _box(ax, 0.65, 0.41, 0.14, 0.18, "$F_{out}=F\\,+$\n$\\mathrm{Conv}_{1\\times1}(F\\odot A)$", fc="white")
    _box(ax, 0.46, 0.72, 0.15, 0.18, "Alignment loss\n$\\lambda\\,[1-\\mathrm{Dice}(\\bar A, P)]$", fc=orange)
    _arrow(ax, 0.06, 0.53, 0.09, 0.71); _arrow(ax, 0.06, 0.47, 0.09, 0.29)
    _arrow(ax, 0.24, 0.71, 0.28, 0.56); _arrow(ax, 0.24, 0.29, 0.28, 0.44)
    _arrow(ax, 0.42, 0.50, 0.46, 0.50); _arrow(ax, 0.42, 0.09, 0.50, 0.41)
    _arrow(ax, 0.61, 0.50, 0.65, 0.50); _arrow(ax, 0.535, 0.59, 0.535, 0.72)
    ax.text(0.47, 0.22, "switch:\ninjection", fontsize=5.3, color=INK2, transform=ax.transAxes, ha="left")
    ax.text(0.62, 0.81, "switch:\nalignment", fontsize=5.3, color=INK2, transform=ax.transAxes, ha="left",
            va="center")
    ax.text(0.84, 1.0, "(e) Evaluation", fontsize=7, color=INK, transform=ax.transAxes, va="top")
    _box(ax, 0.84, 0.64, 0.16, 0.22, "Internal test\nEyePACS, 531 images")
    _box(ax, 0.84, 0.35, 0.16, 0.22, "External test\nAPTOS 2019,\n3,504 images")
    _box(ax, 0.84, 0.06, 0.16, 0.22, "Lesion localisation\nIDRiD, 81 images,\nexpert masks")
    _arrow(ax, 0.79, 0.50, 0.84, 0.50)
    fig.text(0.125, 0.06, "Orange: components switched on and off in the ablation (prior injection, alignment loss, "
             "type of prior). Example image: IDRiD (Porwal et al., 2018), CC BY 4.0.", fontsize=6, color=INK2)
    save(fig, out, "fig_pipeline")


def fig_graphical_abstract(tables, loc, maps: Path, idrid_root: Path, out: Path, image_id: str):
    """Graphical abstract: one IDRiD image with the expert lesion contours and the DR Grad-CAM of the proposed model
    and of the backbone with the lowest lesion AUROC, next to the QWK vs lesion AUROC scatter. Values from the tables."""
    import cv2

    from src.data.io import crop_and_resize, fov_bbox
    a, l = agg(tables), loc_summary(loc)
    worst = min(CONFIGS, key=lambda c: l.loc[c, "auroc_lesions"])
    man = pd.read_csv(ROOT / "data/local/idrid/manifest.csv").set_index("image_id")
    raw = cv2.imdecode(np.fromfile(str(idrid_root / man.loc[image_id, "rel_path"]), np.uint8), cv2.IMREAD_COLOR)
    img = crop_and_resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (708, 1024), bbox=fov_bbox(raw))
    les = np.load(ROOT / "data/local/idrid/masks" / f"{image_id}.npz")["lesions"].astype(np.uint8)
    base = img.copy()
    cs, _ = cv2.findContours(les, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(base, cs, -1, (255, 255, 0), 3)

    fig = plt.figure(figsize=(8.0, 3.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.55], height_ratios=[0.22, 1], wspace=0.06, hspace=0.12)
    t = fig.add_subplot(gs[0, :]); t.axis("off")
    t.text(0.0, 0.85, "Accuracy is not localisation", fontsize=13, fontweight="bold", color=INK, va="top")
    t.text(0.0, 0.05, "12 configurations, 3-5 training seeds each; Grad-CAM of the predicted DR grade compared with "
           "expert lesion masks (IDRiD, 81 images)", fontsize=7.5, color=INK2, va="bottom")
    panels = [(base, "Expert lesion masks\n(IDRiD, yellow)"),
              ("A4", f"{NAMES['A4'].replace(' (proposed)', '')}\nlesion AUROC {l.loc['A4', 'auroc_lesions']:.3f}"),
              (worst, f"{NAMES[worst]}\nlesion AUROC {l.loc[worst, 'auroc_lesions']:.3f}")]
    for k, (src, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        if isinstance(src, str):
            cam = np.load(maps / "maps" / f"{src}_s42" / f"{image_id}_gradcam_dr.npy").astype(np.float32)
            heat = plt.get_cmap("magma")(np.clip(cam, 0, 1))[..., :3]
            ax.imshow((0.55 * heat + 0.45 * img / 255.0).clip(0, 1))
            ax.contour(les, levels=[0.5], colors="#ffff00", linewidths=0.4)
        else:
            ax.imshow(src)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    ax = fig.add_subplot(gs[1, 3])
    for c in CONFIGS:
        g, col, m = GROUP[c]
        x, y = a.loc[(c, "qwk"), "estimate"], l.loc[c, "auroc_lesions"]
        ax.plot(x, y, m, color=col, ms=6, mec="white", mew=0.8, zorder=3)
        if c == "A4":
            ax.plot(x, y, "o", ms=11, mfc="none", mec=INK, mew=1.0, zorder=4)
    ax.set_xlabel("Grading agreement (QWK, internal test)", fontsize=7.5)
    ax.set_ylabel("Lesion localisation (AUROC)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_title("Similar grading, different localisation", fontsize=7.5, color=INK)
    from matplotlib.lines import Line2D
    seen = {}
    for c in CONFIGS:
        g, col, m = GROUP[c]
        seen.setdefault(g, Line2D([], [], ls="", marker=m, color=col, mec="white", ms=6, label=g))
    ax.legend(handles=list(seen.values()), fontsize=6, loc="lower left", handletextpad=0.2)
    ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
    save(fig, out, "graphical_abstract")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--loc", default=str(ROOT / "results/localization_idrid/tables"))
    ap.add_argument("--maps", default=None, help="dir containing maps/<exp>/*.npy (masks read from data/local/idrid)")
    ap.add_argument("--idrid-root", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tables, loc, out = Path(a.tables), Path(a.loc), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_accuracy_vs_localisation(tables, loc, out)
    fig_od_energy(loc, out)
    fig_forest(tables, loc, out)
    fig_seed_variability(tables, out)
    if a.maps and a.idrid_root:
        ids = gallery_images(loc.parent / "per_image" / "A4_s42.csv")
        print("gallery images (25th/50th/75th percentile of A4_s42 lesion AUROC):", ids)
        fig_gallery(Path(a.maps), Path(a.idrid_root), out, ids)
        fig_pipeline(Path(a.idrid_root), out, ids[1])  # example: the median-AUROC gallery image
        fig_graphical_abstract(tables, loc, Path(a.maps), Path(a.idrid_root), out, ids[1])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
