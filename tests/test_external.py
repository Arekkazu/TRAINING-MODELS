"""External validation manifests (APTOS 2019) with fake images (audit v2, N1)."""
import hashlib
import json

import cv2
import numpy as np
import pandas as pd

import torch

from src.data.io import write_png

IDS = {"a1aaaa": (220, 2), "b2bbbb": (80, 1), "c3cccc": (210, 4), "e5eeee": (90, 0), "f6ffff": (90, 3)}


def _fundus(disc_x: int) -> np.ndarray:
    img = np.zeros((200, 300, 3), np.uint8)
    cv2.circle(img, (150, 100), 95, (40, 90, 160), -1)
    cv2.circle(img, (disc_x, 100), 12, (230, 240, 250), -1)
    return img


def _setup(tmp_path):
    images = tmp_path / "train_images"
    for iid, (x, _) in IDS.items():
        write_png(images / f"{iid}.png", _fundus(x))
    # f6ffff is a byte-identical duplicate of e5eeee with a DIFFERENT grade
    (images / "f6ffff.png").write_bytes((images / "e5eeee.png").read_bytes())
    labels = pd.DataFrame({"id_code": list(IDS) + ["d4dddd"],
                           "diagnosis": [g for _, g in IDS.values()] + [1]})
    labels.to_csv(tmp_path / "train.csv", index=False)
    sha_c3 = hashlib.sha1((images / "c3cccc.png").read_bytes()).hexdigest()
    main = pd.DataFrame({"image_id": ["10_left"], "source": ["eyepacs"], "patient_id": ["eyepacs_10"],
                         "sha1": [sha_c3]})                      # c3: byte-identical to a training image
    fused = pd.concat([main, pd.DataFrame({"image_id": ["ap_b2bbbb"], "source": ["aptos"],
                                           "patient_id": ["aptos_b2bbbb"], "sha1": ["x"]})])
    main.to_csv(tmp_path / "main.csv", index=False)
    fused.to_csv(tmp_path / "fused.csv", index=False)
    return images


def _run(tmp_path):
    from prepare_external import main
    images = _setup(tmp_path)
    main(["--csv", str(tmp_path / "train.csv"), "--images", str(images), "--out-dir", str(tmp_path),
          "--variants", "main", "fused", "--train-manifest", str(tmp_path / "main.csv"),
          str(tmp_path / "fused.csv")])
    return images


def test_exclusion_depends_on_the_training_manifest(tmp_path):
    _run(tmp_path)
    m = pd.read_csv(tmp_path / "external_aptos_main.csv")
    f = pd.read_csv(tmp_path / "external_aptos_fused.csv")
    # main model never saw APTOS: b2 (in the fused manifest only) stays
    assert set(m["image_id"]) == {"aptos2019_a1aaaa", "aptos2019_b2bbbb"}
    assert set(f["image_id"]) == {"aptos2019_a1aaaa"}
    assert (m["split"] == "external").all()
    assert m.set_index("image_id").loc["aptos2019_a1aaaa", "disc_side"] == "right"
    exc = pd.read_csv(tmp_path / "external_aptos_fused_excluded.csv").set_index("id_code")["reason"].to_dict()
    assert exc == {"b2bbbb": "in_training_manifest", "c3cccc": "sha1_in_training_manifest",
                   "d4dddd": "missing_file", "e5eeee": "duplicate_sha1_conflicting_grade",
                   "f6ffff": "duplicate_sha1_conflicting_grade"}
    meta = json.loads((tmp_path / "external_aptos_main.json").read_text())
    assert meta["n_images"] == 2 and meta["grades"] == {"1": 1, "2": 1}
    assert not meta["images_root"].startswith(("C:", "/c/"))  # relative to the repository when possible


def test_external_predictions_contract(tmp_path):
    from src.training.config import compose
    from src.training.engine import PRED_COLUMNS, build_everything, evaluate_external, validate_cfg
    images = _run(tmp_path)
    (tmp_path / "ns.json").write_text(json.dumps({"mean": [0.4, 0.3, 0.2], "std": [0.3, 0.2, 0.2]}))
    cfg = validate_cfg(compose(["model=drfnet_baseline", "model.pretrained=false", "data.image_size=[64,96]",
                                "data.num_workers=0", "train.device=cpu",
                                f"paths.norm_stats={(tmp_path / 'ns.json').as_posix()}"]))
    torch.manual_seed(0)
    model, loss_fn = build_everything(cfg, torch.device("cpu"))
    path = evaluate_external(cfg, model, loss_fn, torch.device("cpu"), tmp_path,
                             tmp_path / "external_aptos_main.csv", images)
    pred = pd.read_csv(path)
    assert list(pred.columns) == PRED_COLUMNS
    assert (pred["split"] == "external").all() and len(pred) == 2
    probs = pred[[f"prob_{c}" for c in range(5)]].to_numpy()
    assert np.allclose(probs.sum(1), 1, atol=1e-6) and (probs.argmax(1) == pred["pred"]).all()


