"""External validation manifest (APTOS 2019) with fake images."""
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch

from src.data.io import write_png


def _fundus(disc_x: int) -> np.ndarray:
    img = np.zeros((200, 300, 3), np.uint8)
    cv2.circle(img, (150, 100), 95, (40, 90, 160), -1)
    cv2.circle(img, (disc_x, 100), 12, (230, 240, 250), -1)
    return img


def _setup(tmp_path):
    images = tmp_path / "train_images"
    for iid, x in (("a1aaaa", 220), ("b2bbbb", 80), ("c3cccc", 210)):
        write_png(images / f"{iid}.png", _fundus(x))
    pd.DataFrame({"id_code": ["a1aaaa", "b2bbbb", "c3cccc", "d4dddd"],
                  "diagnosis": [2, 0, 4, 1]}).to_csv(tmp_path / "train.csv", index=False)
    pool = tmp_path / "pool" / "0"
    pool.mkdir(parents=True)
    (pool / "ap_b2bbbb.png").write_bytes(b"preprocessed copy")  # same APTOS id in the pool
    sha_c3 = hashlib.sha1((images / "c3cccc.png").read_bytes()).hexdigest()
    pd.DataFrame({"sha1": [sha_c3]}).to_csv(tmp_path / "manifest.csv", index=False)
    return images


def test_prepare_external_excludes_training_images(tmp_path):
    from prepare_external import main
    images = _setup(tmp_path)
    out = tmp_path / "ext.csv"
    main(["--csv", str(tmp_path / "train.csv"), "--images", str(images), "--out", str(out),
          "--manifests", str(tmp_path / "manifest.csv"), "--pool", str(tmp_path / "pool")])
    df = pd.read_csv(out)
    assert list(df["image_id"]) == ["aptos2019_a1aaaa"]
    assert df.loc[0, "split"] == "external" and df.loc[0, "grade"] == 2
    assert df.loc[0, "disc_side"] == "right"  # bright blob at x=220 of 300
    exc = pd.read_csv(tmp_path / "ext_excluded.csv").set_index("id_code")["reason"].to_dict()
    assert exc == {"b2bbbb": "in_training_pool", "c3cccc": "sha1_in_manifest", "d4dddd": "missing_file"}
    info = json.loads((tmp_path / "ext.json").read_text())
    assert info["n_images"] == 1


def test_external_predictions_contract(tmp_path):
    from prepare_external import main
    from src.training.config import compose
    from src.training.engine import PRED_COLUMNS, build_everything, evaluate_external, validate_cfg
    images = _setup(tmp_path)
    out = tmp_path / "ext.csv"
    main(["--csv", str(tmp_path / "train.csv"), "--images", str(images), "--out", str(out),
          "--manifests", str(tmp_path / "manifest.csv"), "--pool", str(tmp_path / "pool")])
    (tmp_path / "ns.json").write_text(json.dumps({"mean": [0.4, 0.3, 0.2], "std": [0.3, 0.2, 0.2]}))
    cfg = validate_cfg(compose(["model=drfnet_baseline", "model.pretrained=false", "data.image_size=[64,96]",
                   "data.num_workers=0", "train.device=cpu", f"paths.norm_stats={(tmp_path / 'ns.json').as_posix()}"]))
    torch.manual_seed(0)
    model, loss_fn = build_everything(cfg, torch.device("cpu"))
    path = evaluate_external(cfg, model, loss_fn, torch.device("cpu"), tmp_path, out, images)
    pred = pd.read_csv(path)
    assert list(pred.columns) == PRED_COLUMNS
    assert (pred["split"] == "external").all() and len(pred) == 1
    probs = pred[[f"prob_{c}" for c in range(5)]].to_numpy()
    assert np.allclose(probs.sum(1), 1, atol=1e-6) and (probs.argmax(1) == pred["pred"]).all()
