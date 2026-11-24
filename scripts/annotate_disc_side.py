#!/usr/bin/env python
"""Manual annotation of the optic-disc side (to validate the image heuristic).

    python scripts/annotate_disc_side.py --annotator DR_X [--n 240] [--seed 42]
        [--manifests data/manifest.csv data/manifest_fused.csv]

1. A stratified sample (source x grade x heuristic-confidence bin, >= --n
   images, seeded) is drawn once and saved to data/disc_side_annotation_sample.csv;
   later sessions reuse it.
2. A matplotlib window shows one image at a time (FOV-cropped; the heuristic's
   answer is NOT shown, so the annotation is blind). Keys:
      left arrow  = disc on the LEFT of the image
      right arrow = disc on the RIGHT
      down arrow  = disc not visible / cannot tell
      u           = undo the last annotation
      q           = save and quit
3. Every key press is saved to data/disc_side_annotations.csv (resumable: the
   images already annotated are skipped).
Then run scripts/validate_disc_heuristic.py.
"""
import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from src.data.disc_annotation import AnnotationStore, stratified_sample
from src.data.io import crop_and_resize, read_rgb

KEYS = {"left": "left", "right": "right", "down": "not_visible"}


def load_pool(manifests):
    dfs = [pd.read_csv(_bootstrap.ROOT / m, dtype={"image_id": str}) for m in manifests]
    return pd.concat(dfs).drop_duplicates("image_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--manifests", nargs="+", default=["data/manifest.csv", "data/manifest_fused.csv"])
    ap.add_argument("--sample", default="data/disc_side_annotation_sample.csv")
    ap.add_argument("--out", default="data/disc_side_annotations.csv")
    ap.add_argument("--data-root", default="dataset/fused_dataset")
    a = ap.parse_args()
    root = _bootstrap.ROOT
    sample_path = root / a.sample
    if sample_path.exists():
        sample = pd.read_csv(sample_path, dtype={"image_id": str})
        print(f"reusing sample {a.sample} ({len(sample)} images)")
    else:
        sample = stratified_sample(load_pool(a.manifests), a.n, a.seed)
        sample.to_csv(sample_path, index=False, lineterminator="\n")
        print(f"new stratified sample -> {a.sample} ({len(sample)} images)")
    store = AnnotationStore(root / a.out, a.annotator)
    todo = [i for i in range(len(sample)) if sample.loc[i, "image_id"] not in store.done()]
    print(f"{len(sample) - len(todo)} already annotated, {len(todo)} to go")
    if not todo:
        return

    import matplotlib.pyplot as plt
    plt.rcParams["keymap.back"] = []  # free the arrow keys from matplotlib's navigation
    plt.rcParams["keymap.forward"] = []
    plt.rcParams["keymap.quit"] = []
    fig, ax = plt.subplots(figsize=(10, 7))
    state = {"pos": 0}

    def show():
        if state["pos"] >= len(todo):
            plt.close(fig)
            return
        row = sample.loc[todo[state["pos"]]]
        img = crop_and_resize(read_rgb(root / a.data_root / row["rel_path"]), (512, 736))
        ax.clear()
        ax.imshow(img)
        ax.set_axis_off()
        done = len(store.done())
        ax.set_title(f"{done + 1}/{len(sample)}  {row['image_id']}   "
                     f"[<- left | -> right | v not visible | u undo | q quit]", fontsize=10)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in KEYS:
            store.add(sample.loc[todo[state["pos"]]], KEYS[event.key])
            state["pos"] += 1
            show()
        elif event.key == "u":
            iid = store.undo()
            if iid is not None:
                idx = sample.index[sample["image_id"] == iid][0]
                if idx in todo:
                    state["pos"] = todo.index(idx)
                else:
                    todo.insert(state["pos"], idx)
                show()
        elif event.key == "q":
            store.save()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()
    print(f"saved {len(store.done())} annotations -> {a.out}")


if __name__ == "__main__":
    main()
