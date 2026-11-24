#!/usr/bin/env python
"""Deployment benchmark: FP32 / FP16 / INT8 at data.image_size.

    python scripts/quantize_benchmark.py --exp-dir results/A4_s42 [--runs 1000] [--warmup 50]
        [--calib-batches 32] [--variants fp32 fp16 int8 fp32_cpu]

Variants
  fp32      GPU (CUDA) if available, else CPU
  fp16      GPU, ``model.half()`` (skipped without CUDA)
  int8      CPU x86, post-training static quantisation with torch.ao FX
            (qconfig "x86", or "onednn" where x86 is unavailable, calibration on the VALIDATION split). The anatomical
            attention modules are kept in FP32 (non-traceable leaves).
  fp32_cpu  CPU FP32 reference for the INT8 latency comparison

For each variant: metrics on the TEST split (accuracy, macro F1, macro AUC OvR),
serialized state_dict size (MB), model latency mean +- SD over ``--runs`` batch-1
forward passes after ``--warmup`` passes. Writes in the experiment folder:
  quantization.json                 {variant: {accuracy, f1_macro, auc_macro, size_mb,
                                      latency_ms_mean, latency_ms_std, n_runs, device,
                                      hardware, image_size, ...}}
  predictions_test_<variant>.csv    same schema as predictions_test.csv
The CPU preprocessing needed at inference (FOV crop/resize, disc-side heuristic,
prior lookup) is timed separately (preprocess_ms_*) and NOT included in
latency_ms_*. INT8 is partial (attention modules stay FP32): report it as such.
"""
import argparse
import copy
import io
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from _exp import load_experiment
from src.data.dataset import build_dataset
from src.models.attention.anatomical_attention import AnatomicalAttentionModule
from src.training.engine import cpu_name, make_loader, predictions_frame


def hardware(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return cpu_name()


def preprocessing_latency(ds, n_images: int = 50) -> dict:
    """CPU time per image of the inference-time preprocessing that the model
    latency does NOT include: FOV crop + resize, optic-disc side estimation
    (same heuristic as split_dataset.py), prior lookup and normalisation.
    Images are decoded beforehand (file I/O and JPEG/PNG decoding excluded)."""
    from src.data.disc_side import estimate_disc_side_v2 as estimate_disc_side
    from src.data.io import crop_and_resize, read_rgb
    from src.data.transforms import normalize
    raws = [read_rgb(ds.data_root / ds.df.iloc[i]["rel_path"]) for i in range(min(n_images, len(ds)))]
    times = []
    for raw in raws:
        t0 = time.perf_counter()
        side, _ = estimate_disc_side(raw)
        img = crop_and_resize(raw, ds.size, fov_crop=ds.fov_crop).astype(np.float32) / 255.0
        normalize(img, ds.mean, ds.std)
        ds.priors(side)
        times.append((time.perf_counter() - t0) * 1e3)
    return {"preprocess_ms_mean": round(float(np.mean(times)), 4),
            "preprocess_ms_std": round(float(np.std(times, ddof=1)) if len(times) > 1 else 0.0, 4),
            "preprocess_n_images": len(times),
            "preprocess_note": "CPU: FOV crop+resize, disc-side heuristic, prior lookup, normalisation; "
                               "excludes file decoding; not included in latency_ms_*"}


def size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.getbuffer().nbytes / 2**20, 3)


@torch.no_grad()
def infer(model, loader, device, dtype, max_batches=None):
    probs, labels, idx = [], [], []
    for b, batch in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = batch["image"].to(device, dtype)
        p = batch["prior"].to(device, dtype)
        logits, _ = model(x, p)
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        labels.append(batch["label"].numpy())
        idx.append(batch["index"].numpy())
    return {"probs": np.concatenate(probs), "labels": np.concatenate(labels), "index": np.concatenate(idx)}


@torch.no_grad()
def latency(model, device, dtype, h, w, runs, warmup):
    x = torch.randn(1, 3, h, w, device=device, dtype=dtype)
    p = torch.rand(1, 1, h, w, device=device, dtype=dtype)
    for _ in range(warmup):
        model(x, p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x, p)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.mean(times)), float(np.std(times, ddof=1)) if runs > 1 else 0.0


def quant_engine() -> str:
    """x86 (fbgemm+onednn) where available; Windows wheels of torch 2.11 ship only onednn."""
    for e in ("x86", "fbgemm", "onednn"):
        if e in torch.backends.quantized.supported_engines:
            return e
    raise RuntimeError(f"no quantized engine among {torch.backends.quantized.supported_engines}")


def quantize_int8(model_fp32_cpu, calib_loader, calib_batches, h, w):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.fx.custom_config import PrepareCustomConfig
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    engine = quant_engine()
    torch.backends.quantized.engine = engine
    example = (torch.randn(1, 3, h, w), torch.rand(1, 1, h, w))
    pcc = PrepareCustomConfig().set_non_traceable_module_classes([AnatomicalAttentionModule])
    prepared = prepare_fx(copy.deepcopy(model_fp32_cpu).eval(), get_default_qconfig_mapping(engine),
                          example, prepare_custom_config=pcc)
    with torch.no_grad():
        for b, batch in enumerate(calib_loader):
            if b >= calib_batches:
                break
            prepared(batch["image"], batch["prior"])
    return convert_fx(prepared)


def metrics(out) -> dict:
    y, pr = out["labels"], out["probs"]
    pred = pr.argmax(1)
    try:
        auc = float(roc_auc_score(y, pr, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {"accuracy": float((pred == y).mean()), "f1_macro": float(f1_score(y, pred, average="macro")),
            "auc_macro": auc, "n_test": int(len(y))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--variants", nargs="+", default=["fp32", "fp16", "int8", "fp32_cpu"])
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--calib-batches", type=int, default=32)
    ap.add_argument("--max-test-batches", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()

    exp, cfg, model, _, dev = load_experiment(a.exp_dir, device="cpu")
    h, w = (int(v) for v in cfg.data.image_size)
    cfg.data.num_workers = min(int(cfg.data.num_workers), 2)
    test_ds = build_dataset(cfg, "test", _bootstrap.ROOT, train=False)
    val_ds = build_dataset(cfg, "val", _bootstrap.ROOT, train=False)
    test_loader = make_loader(test_ds, cfg, False, 8)
    calib_loader = make_loader(val_ds, cfg, False, 8)
    cuda = torch.device("cuda") if torch.cuda.is_available() and torch.cuda.device_count() > 0 else None
    model_cpu = model.cpu().eval()

    pre = preprocessing_latency(test_ds)
    print("preprocessing", json.dumps(pre))
    results = {}
    out_json = exp / "quantization.json"
    if out_json.exists():
        results = json.loads(out_json.read_text(encoding="utf-8"))
    for v in a.variants:
        if v == "fp32":
            device, dtype, m = (cuda or torch.device("cpu")), torch.float32, copy.deepcopy(model_cpu)
        elif v == "fp16":
            if cuda is None:
                print("[fp16] skipped: no CUDA device")
                continue
            device, dtype, m = cuda, torch.float16, copy.deepcopy(model_cpu).half()
        elif v == "int8":
            device, dtype = torch.device("cpu"), torch.float32
            m = quantize_int8(model_cpu, calib_loader, a.calib_batches, h, w)
        elif v == "fp32_cpu":
            device, dtype, m = torch.device("cpu"), torch.float32, copy.deepcopy(model_cpu)
        else:
            raise ValueError(v)
        m = m.to(device).eval()
        out = infer(m, test_loader, device, dtype, a.max_test_batches)
        predictions_frame(test_ds, out, cfg, "test").to_csv(exp / f"predictions_test_{v}.csv", index=False,
                                                             lineterminator="\n")
        lat_mean, lat_std = latency(m, device, dtype, h, w, a.runs, a.warmup)
        res = {**metrics(out), "size_mb": size_mb(m), "latency_ms_mean": round(lat_mean, 4),
               "latency_ms_std": round(lat_std, 4), "n_runs": a.runs, "warmup": a.warmup,
               "batch_size": 1, "device": device.type, "hardware": hardware(device),
               "image_size": [h, w], "torch": torch.__version__,
               "threads": torch.get_num_threads() if device.type == "cpu" else None,
               "int8_scope": ("partial: backbone INT8, anatomical attention modules FP32" if v == "int8" else None),
               **pre}
        if v == "int8":
            res["calibration"] = f"val split, {a.calib_batches} batches x 8 images"
            res["quant_engine"] = quant_engine()
        results[v] = res
        print(v, json.dumps(res))
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out_json}")


if __name__ == "__main__":
    main()
