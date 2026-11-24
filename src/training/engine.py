"""Training / evaluation engine shared by train.py, evaluate.py and the BO script.

Gradient accumulation: the loss of each micro-batch is divided by the number of
micro-batches in its accumulation group (the last group of an epoch may be
shorter), so every optimizer step averages its micro-batch losses; micro-batches
are weighted equally (a short last micro-batch weighs as a full one). BatchNorm
statistics use the PHYSICAL batch (train.batch_size), which depends on the GPU.

Protocol (config ``train``): AdamW, cosine annealing (T_max = epochs), early
stopping on ``train.monitor`` (validation CE) with patience 10, AMP on CUDA,
gradient clipping 1.0, optional gradient accumulation, deterministic seeding.

Outputs in ``results/<exp_id>/``: config_resolved.yaml, git_commit.txt, env.txt,
train.log, train_log.csv, best.ckpt, predictions_{val,test}.csv.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from ..data.dataset import build_dataset
from ..models.factory import build_model
from ..utils.reproducibility import make_generator, seed_worker, set_seed
from .loss_functions import build_loss
from .train_metrics import accuracy, per_class_sensitivity

ROOT = Path(__file__).resolve().parents[2]
PRED_COLUMNS = ["image_id", "patient_id", "source", "eye", "grade", "pred",
                "prob_0", "prob_1", "prob_2", "prob_3", "prob_4",
                "model", "exp_id", "seed", "split"]

log = logging.getLogger("dr")


# ----------------------------------------------------------------------------- utils
def setup_logging(out_dir: Path | None = None) -> None:
    log.setLevel(logging.INFO)
    for h in list(log.handlers):
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    log.propagate = False


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        # device_count() > 0: with CUDA_VISIBLE_DEVICES="" some builds still report is_available()
        return torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
    return torch.device(name)


def results_dir(cfg) -> Path:
    return ROOT / cfg.paths.results_dir / str(cfg.exp_id)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                          cwd=ROOT, text=True).rstrip("\n")
        lines = [sha, f"dirty: {'yes' if changed.strip() else 'no'}"]
        if changed.strip():
            lines += ["changed files (git status --porcelain):"] + [f"  {l}" for l in changed.splitlines()]
        return "\n".join(lines)
    except Exception as e:  # pragma: no cover
        return f"unknown ({e})"


def cpu_name() -> str:
    """CPU model (Linux: /proc/cpuinfo 'model name'; elsewhere platform.processor())."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def nvidia_driver() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True, timeout=20).strip().replace("\n", "; ")
    except Exception as e:  # pragma: no cover
        return f"unavailable ({type(e).__name__})"


PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "opencv-python-headless", "opencv-python",
            "hydra-core", "omegaconf", "optuna", "PyYAML", "matplotlib", "pillow", "statsmodels")


def package_versions() -> list[str]:
    from importlib import metadata
    out = []
    for name in PACKAGES:
        try:
            out.append(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    return out


def _cudnn_version() -> str:
    """cuDNN version; robust when no GPU is visible (CUDA_VISIBLE_DEVICES="")."""
    try:
        return str(torch.backends.cudnn.version())
    except Exception as e:  # pragma: no cover - depends on the driver
        return f"unavailable ({type(e).__name__})"


def env_report(device: torch.device) -> str:
    lines = [f"python: {sys.version.split()[0]}", f"platform: {platform.platform()}",
             f"cpu: {cpu_name()}", f"cpu_count: {os.cpu_count()}", f"torch: {torch.__version__}",
             f"cuda (torch build): {torch.version.cuda}", f"cudnn: {_cudnn_version()}",
             f"device: {device}"]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            lines.append(f"gpu{i}: {p.name}, {p.total_memory / 2**30:.1f} GiB")
        lines.append(f"nvidia-smi: {nvidia_driver()}")
    try:
        import torchvision
        lines.append(f"torchvision: {torchvision.__version__}")
    except Exception:
        pass
    lines += package_versions()
    return "\n".join(lines) + "\n"


def write_run_info(out_dir: Path, cfg: DictConfig, device: torch.device) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    (out_dir / "git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
    (out_dir / "env.txt").write_text(env_report(device), encoding="utf-8")


def accumulation_steps(cfg) -> int:
    """Gradient-accumulation steps so that batch_size * steps = effective_batch_size."""
    eff = cfg.train.get("effective_batch_size")
    bs = int(cfg.train.batch_size)
    if eff:
        if int(eff) % bs:
            raise ValueError(f"train.effective_batch_size={eff} is not a multiple of train.batch_size={bs}")
        return int(eff) // bs
    return max(1, int(cfg.train.get("accumulate_grad_batches") or 1))


def validate_cfg(cfg: DictConfig) -> DictConfig:
    """Make the mechanism flags consistent.

    Models without attention modules (``model.use_attention=false``, e.g.
    EfficientNetB3Plain, DRFNetBaseline) cannot inject the prior nor be aligned
    with it: both flags are switched off with a warning (and the effective value
    is what config_resolved.yaml records)."""
    m, l = cfg.model, cfg.loss
    if not m.use_attention:
        for node, key in ((l, "use_alignment_loss"), (m, "use_prior_injection")):
            if node[key]:
                log.warning("%s has no attention modules: setting %s=false",
                            m.name, ("loss." if node is l else "model.") + key)
                warnings.warn(f"{m.name}: {key} forced to false (model.use_attention=false)")
                node[key] = False
    cfg.train.accumulate_grad_batches = accumulation_steps(cfg)  # recorded in config_resolved.yaml
    return cfg


# ----------------------------------------------------------------------------- data
def make_loader(ds, cfg, train: bool, batch_size: int) -> DataLoader:
    nw = int(cfg.data.num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=False,
                      num_workers=nw, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=make_generator(int(cfg.seed)),
                      persistent_workers=nw > 0)


# ----------------------------------------------------------------------------- loops
def _autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=bool(enabled and device.type == "cuda"))


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, cfg) -> dict:
    model.train()
    accum = accumulation_steps(cfg)
    max_b = cfg.train.max_train_batches
    tot = {"total": 0.0, "ce": 0.0, "att": 0.0}
    n, correct = 0, 0
    optimizer.zero_grad(set_to_none=True)
    nb = len(loader) if not max_b else min(len(loader), int(max_b))
    for b, batch in enumerate(loader):
        if b >= nb:
            break
        x = batch["image"].to(device, non_blocking=True)
        p = batch["prior"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with _autocast(device, cfg.train.amp):
            logits, maps = model(x, p)
        losses = loss_fn(logits, y, maps, p)
        group = min(accum, nb - (b // accum) * accum)  # size of this accumulation group (last may be short)
        scaler.scale(losses["total"] / group).backward()
        if (b + 1) % accum == 0 or (b + 1) == nb:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        bs = y.shape[0]
        for k in tot:
            tot[k] += float(losses[k].detach()) * bs
        correct += int((logits.argmax(1) == y).sum())
        n += bs
    return {f"train_{k}": v / max(n, 1) for k, v in tot.items()} | {"train_acc": correct / max(n, 1)}


@torch.no_grad()
def run_inference(model, loader, loss_fn, device, cfg, max_batches=None) -> dict:
    model.eval()
    tot = {"total": 0.0, "ce": 0.0, "att": 0.0}
    probs, labels, idx = [], [], []
    n = 0
    for b, batch in enumerate(loader):
        if max_batches and b >= int(max_batches):
            break
        x = batch["image"].to(device, non_blocking=True)
        p = batch["prior"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with _autocast(device, cfg.train.amp):
            logits, maps = model(x, p)
        if loss_fn is not None:
            losses = loss_fn(logits, y, maps, p)
            for k in tot:
                tot[k] += float(losses[k]) * y.shape[0]
        n += y.shape[0]
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        labels.append(y.cpu().numpy())
        idx.append(batch["index"].numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, cfg.data.num_classes))
    labels = np.concatenate(labels) if labels else np.zeros(0, int)
    return {"loss": {k: v / max(n, 1) for k, v in tot.items()},
            "probs": probs, "labels": labels, "index": np.concatenate(idx) if idx else np.zeros(0, int)}


def predictions_frame(ds, out: dict, cfg, split: str) -> pd.DataFrame:
    meta = ds.df.iloc[out["index"]].reset_index(drop=True)
    df = pd.DataFrame({
        "image_id": meta["image_id"], "patient_id": meta["patient_id"],
        "source": meta["source"], "eye": meta["eye"], "grade": meta["grade"].astype(int),
        "pred": out["probs"].argmax(1).astype(int),
    })
    for c in range(out["probs"].shape[1]):
        df[f"prob_{c}"] = np.round(out["probs"][:, c].astype(np.float64), 8)
    df["model"] = cfg.model.name
    df["exp_id"] = str(cfg.exp_id)
    df["seed"] = int(cfg.seed)
    df["split"] = split
    assert (df["grade"].values == out["labels"]).all()
    return df[PRED_COLUMNS]


# ----------------------------------------------------------------------------- main API
def build_everything(cfg, device):
    model = build_model(cfg.model, cfg.data.num_classes).to(device)
    loss_fn = build_loss(cfg.loss).to(device)
    return model, loss_fn


def load_checkpoint(model, path: Path, device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt


def evaluate_splits(cfg, model, loss_fn, device, out_dir: Path, splits=None) -> dict:
    """Write predictions_<split>.csv for each split; returns {split: path}."""
    written = {}
    for split in (splits or list(cfg.eval.splits)):
        ds = build_dataset(cfg, split, ROOT, train=False)
        loader = make_loader(ds, cfg, False, int(cfg.eval.batch_size))
        out = run_inference(model, loader, loss_fn, device, cfg)
        df = predictions_frame(ds, out, cfg, split)
        path = out_dir / f"predictions_{split}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        log.info("[%s] %d predictions -> %s (acc %.4f, loss_ce %.4f)", split, len(df),
                 path.relative_to(ROOT) if path.is_relative_to(ROOT) else path,
                 accuracy(df["grade"], df["pred"]), out["loss"]["ce"])
        written[split] = path
    return written


def evaluate_external(cfg, model, loss_fn, device, out_dir: Path, manifest: Path, images_root: Path,
                      name: str = "external") -> Path:
    """predictions_<name>.csv for an external manifest (split column = ``external``)."""
    df = pd.read_csv(manifest, dtype={"image_id": str, "patient_id": str})
    df = df.sort_values(["grade", "image_id"]).reset_index(drop=True)
    ds = build_dataset(cfg, "external", ROOT, train=False, df=df, data_root=images_root)
    loader = make_loader(ds, cfg, False, int(cfg.eval.batch_size))
    out = run_inference(model, loader, loss_fn, device, cfg)
    pred = predictions_frame(ds, out, cfg, "external")
    path = out_dir / f"predictions_{name}.csv"
    pred.to_csv(path, index=False, lineterminator="\n")
    log.info("[external] %d predictions -> %s (acc %.4f)", len(pred), path, accuracy(pred["grade"], pred["pred"]))
    return path


def run_training(cfg: DictConfig, trial=None, out_dir: Path | None = None,
                 predict: bool = True) -> dict[str, Any]:
    """Train one configuration. With ``trial`` (Optuna) report the monitored
    metric every epoch and allow pruning. Returns a summary dict."""
    cfg = validate_cfg(cfg)
    out_dir = out_dir or results_dir(cfg)
    if out_dir.exists() and any((out_dir / f).exists() for f in ("best.ckpt", "predictions_test.csv",
                                                                  "train_log.csv"))             and not cfg.get("overwrite", False):
        raise FileExistsError(f"{out_dir} already contains a run; use another exp_id or overwrite=true")
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)
    device = resolve_device(cfg.train.device)
    set_seed(int(cfg.seed), bool(cfg.train.deterministic))
    write_run_info(out_dir, cfg, device)
    log.info("exp_id=%s model=%s device=%s out=%s", cfg.exp_id, cfg.model.name, device, out_dir)

    train_ds = build_dataset(cfg, "train", ROOT)
    val_ds = build_dataset(cfg, "val", ROOT, train=False)
    train_loader = make_loader(train_ds, cfg, True, int(cfg.train.batch_size))
    val_loader = make_loader(val_ds, cfg, False, int(cfg.eval.batch_size))
    log.info("train=%d val=%d images, image_size=%s", len(train_ds), len(val_ds), list(cfg.data.image_size))
    log.info("batch %d x accumulation %d = effective batch %d", int(cfg.train.batch_size),
             accumulation_steps(cfg), int(cfg.train.batch_size) * accumulation_steps(cfg))

    model, loss_fn = build_everything(cfg, device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("parameters: %d", n_params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr),
                                  weight_decay=float(cfg.train.weight_decay))
    epochs = int(cfg.train.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=float(cfg.train.eta_min))
    scaler = torch.amp.GradScaler(device.type, enabled=bool(cfg.train.amp and device.type == "cuda"))

    monitor = str(cfg.train.monitor)
    best, best_epoch, bad = math.inf, -1, 0
    patience = int(cfg.train.early_stopping_patience)
    log_path = out_dir / "train_log.csv"
    fields = (["epoch", "lr", "train_total", "train_ce", "train_att", "train_acc",
               "val_total", "val_ce", "val_att", "val_acc"]
              + [f"val_sens_{c}" for c in range(cfg.data.num_classes)] + ["seconds"])
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fields)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, cfg)
        va = run_inference(model, val_loader, loss_fn, device, cfg, cfg.train.max_val_batches)
        scheduler.step()
        y_pred = va["probs"].argmax(1) if len(va["probs"]) else np.zeros(0, int)
        row = {"epoch": epoch, "lr": lr, **tr,
               "val_total": va["loss"]["total"], "val_ce": va["loss"]["ce"], "val_att": va["loss"]["att"],
               "val_acc": accuracy(va["labels"], y_pred)}
        for c, s in enumerate(per_class_sensitivity(va["labels"], y_pred, cfg.data.num_classes)):
            row[f"val_sens_{c}"] = s
        row["seconds"] = round(time.time() - t0, 1)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        log.info("epoch %d/%d lr=%.2e train_ce=%.4f val_ce=%.4f val_att=%.4f val_acc=%.4f (%.0fs)",
                 epoch, epochs, lr, tr["train_ce"], row["val_ce"], row["val_att"], row["val_acc"],
                 row["seconds"])
        current = row[monitor]
        if not math.isfinite(current):
            log.warning("non-finite %s at epoch %d", monitor, epoch)
        if current < best:
            best, best_epoch, bad = current, epoch, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, monitor: current,
                        "config": OmegaConf.to_container(cfg, resolve=True)}, out_dir / "best.ckpt")
        else:
            bad += 1
        if trial is not None:
            import optuna
            trial.report(current, epoch)
            if trial.should_prune():
                log.info("trial pruned at epoch %d", epoch)
                raise optuna.TrialPruned()
        if bad >= patience:
            log.info("early stopping at epoch %d (best %s=%.4f at epoch %d)", epoch, monitor, best, best_epoch)
            break

    summary = {"exp_id": str(cfg.exp_id), "best_epoch": best_epoch, f"best_{monitor}": best,
               "parameters": n_params, "out_dir": str(out_dir)}
    if best_epoch < 1:
        with open(out_dir / "summary.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(summary | {"status": "failed: no finite validation loss"}, f, sort_keys=False)
        raise RuntimeError(f"{cfg.exp_id}: {monitor} never finite/improving; no checkpoint written")
    if predict:
        load_checkpoint(model, out_dir / "best.ckpt", device)
        summary["predictions"] = {k: str(v) for k, v in
                                  evaluate_splits(cfg, model, loss_fn, device, out_dir).items()}
    with open(out_dir / "summary.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    return summary
