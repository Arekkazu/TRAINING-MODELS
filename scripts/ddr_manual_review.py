#!/usr/bin/env python
"""Material for the author's two manual checks on DDR (results/localization_ddr/PROTOCOL.md, block B).

    python scripts/ddr_manual_review.py --ddr-root <.../lesion_segmentation>

Writes to data/local/ddr/ (not versioned): overlays/ + overlays.html (30 random images, seed 2026) and
disc_sample.csv (100 random images, then the rest in random order as reserve), read by scripts/annotate_disc_side.py.
Nothing shown contains a model output or the disc-side heuristic.
"""
import argparse

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from localization_ddr import LOCAL, _abs, read_raw_mask
from localization_idrid import LESION_UNION
from src.data.io import read_rgb

COLOURS = {"MA": (255, 0, 255), "HE": (0, 90, 255), "EX": (0, 230, 0), "SE": (0, 255, 255)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ddr-root", required=True)
    ap.add_argument("--n-overlays", type=int, default=30)
    ap.add_argument("--n-discs", type=int, default=100)
    a = ap.parse_args()
    root, out = _abs(a.ddr_root), _abs(LOCAL)
    df = pd.read_csv(out / "check.csv", dtype={"image_id": str}).sort_values("image_id").reset_index(drop=True)
    pick = df.sample(a.n_overlays, random_state=2026).reset_index(drop=True)
    (out / "overlays").mkdir(exist_ok=True)
    items = []
    for i, r in pick.iterrows():
        img = read_rgb(root / r["rel_path"])
        ov, t = img.copy(), max(2, img.shape[1] // 900)
        for k in LESION_UNION:
            m = (read_raw_mask(root / r[f"mask_{k}"]) > 0).astype(np.uint8)
            cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnt, -1, COLOURS[k], t)
        names = []
        for tag, im in (("a", img), ("b", ov)):
            f = 1600 / im.shape[1]
            im = cv2.resize(im, (1600, round(im.shape[0] * f)), interpolation=cv2.INTER_AREA)
            names.append(f"overlays/{i + 1:02d}{tag}.jpg")
            cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out / names[-1]))
        items.append(f'<section><h2>{i + 1}</h2><div><a href="{names[0]}" target="_blank"><img loading="lazy" '
                     f'src="{names[0]}" alt="Imagen {i + 1}"></a><a href="{names[1]}" target="_blank"><img '
                     f'loading="lazy" src="{names[1]}" alt="Imagen {i + 1} con contornos"></a></div></section>')
    key = " ".join(f'<b style="color:rgb{COLOURS[k]}">{n}</b>' for k, n in
                   (("MA", "microaneurismas"), ("HE", "hemorragias"), ("EX", "exudados duros"),
                    ("SE", "exudados blandos")))
    (out / "overlays.html").write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>Revisión de máscaras de DDR</title><style>'
        'body{background:#181818;color:#eee;font:16px system-ui;margin:24px}div{display:grid;'
        'grid-template-columns:1fr 1fr;gap:8px}img{width:100%}h2{margin:28px 0 8px}</style>'
        '<h1>Revisión de máscaras de DDR</h1><p>¿Los contornos caen sobre las lesiones? Apunta los números de las '
        'imágenes donde estén claramente desplazados. No importa si falta alguna lesión. Pulsa una imagen para '
        f'ampliarla.</p><p>{key}</p>{"".join(items)}</html>', encoding="utf-8")
    pick[["image_id"]].assign(number=range(1, len(pick) + 1)).to_csv(out / "overlays_key.csv", index=False)

    s = df.sample(frac=1, random_state=2027).reset_index(drop=True)
    s = pd.DataFrame({"image_id": s["image_id"], "rel_path": s["rel_path"], "source": "ddr", "grade": -1,
                      "eye": "unknown", "disc_side": "", "disc_confidence": np.nan})
    s.head(a.n_discs).to_csv(out / "disc_sample.csv", index=False)
    s.iloc[a.n_discs:].to_csv(out / "disc_sample_reserve.csv", index=False)
    print(f"{len(pick)} overlays -> {out / 'overlays.html'} | {a.n_discs} images -> {out / 'disc_sample.csv'}")


if __name__ == "__main__":
    main()
