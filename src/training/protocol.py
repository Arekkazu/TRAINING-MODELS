"""Shared experimental protocol: architectures, baseline flags, per-model BO files.

Author decision (2026-11-24): every architecture gets its own Bayesian search
with an identical budget (trials, epochs per trial, pruner, sampler seed) over
the hyper-parameters that exist in it: eta, beta, p_drop always; alpha0 when the
model has attention modules; gamma0 when it injects the prior; lambda_att when it
uses the alignment loss. Baselines are "reference backbones equipped with the
same attention module" (prior injection + alignment loss where they have
attention): ``prior_mode="same"``.
"""

from __future__ import annotations

from pathlib import Path

MODELS = {  # config group -> class name
    "csanet_medical": "CSANetMedical",
    "efficientnet_b3_plain": "EfficientNetB3Plain",
    "agcnn_medical": "AGCNNMedical",
    "marrnet_medical": "MARRNetMedical",
    "camcl_medical": "CAMCLMedical",
    "drfnet_baseline": "DRFNetBaseline",
    "csanet_small": "CSANetSmall",
    "csanet_large": "CSANetLarge",
}
NO_ATTENTION = {"efficientnet_b3_plain", "drfnet_baseline"}
BASELINES = ["efficientnet_b3_plain", "agcnn_medical", "marrnet_medical", "camcl_medical", "drfnet_baseline"]
PROPOSED = "csanet_medical"


def baseline_overrides(group: str, prior_mode: str = "same") -> list[str]:
    """Mechanism flags of a baseline under the chosen prior mode."""
    if group in NO_ATTENTION or prior_mode == "off":
        return ["model.use_prior_injection=false", "loss.use_alignment_loss=false"]
    return ["model.use_prior_injection=true", "loss.use_alignment_loss=true"]


def active_space(space: dict, cfg) -> dict:
    """Subset of the search space whose hyper-parameters exist in this config."""
    exists = {
        "model.alpha0": bool(cfg.model.use_attention),
        "model.gamma0": bool(cfg.model.use_attention and cfg.model.use_prior_injection),
        "loss.lambda_att": bool(cfg.model.use_attention and cfg.loss.use_alignment_loss),
    }
    return {k: v for k, v in space.items() if exists.get(k, True)}


def bo_dir(model_name: str, results_dir: str = "results", dataset: str = "eyepacs") -> str:
    prefix = "" if dataset == "eyepacs" else f"{dataset}_"
    return f"{results_dir}/{prefix}bo_{model_name}"


def best_params_path(model_name: str, results_dir: str = "results", dataset: str = "eyepacs") -> str:
    return f"{bo_dir(model_name, results_dir, dataset)}/best_params_{model_name}.yaml"


def exp_prefix(dataset: str) -> str:
    return "" if dataset == "eyepacs" else f"{dataset}_"


def exists(root: Path, rel: str) -> bool:
    return (root / rel).exists()


def parse_batch_map(items) -> dict[str, int]:
    """["csanet_medical=4", "agcnn_medical=8"] -> {"csanet_medical": 4, ...} (config-group names)."""
    out = {}
    for it in items or []:
        g, n = it.split("=", 1)
        if g not in MODELS:
            raise ValueError(f"unknown model group {g!r} in batch map; expected one of {list(MODELS)}")
        out[g] = int(n)
    return out


def apply_batch_map(jobs, batch_map: dict[str, int], key: str = "train.batch_size"):
    """Append ``key=N`` to each job whose ``model=<group>`` is in the map (physical batch per
    model; the effective batch stays train.effective_batch_size)."""
    if not batch_map:
        return jobs
    out = []
    for exp_id, ov in jobs:
        group = next((o.split("=", 1)[1] for o in ov if o.startswith("model=")), None)
        out.append((exp_id, [*ov, f"{key}={batch_map[group]}"] if group in batch_map else ov))
    return out
