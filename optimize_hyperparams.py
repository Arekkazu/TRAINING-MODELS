#!/usr/bin/env python3
"""
Bayesian Hyperparameter Optimization para CSANetMedical y MARRNetMedical.
Usa Optuna con TPE sampler + MedianPruner para cancelar trials malos temprano.

Uso:
    python optimize_hyperparams.py --model CSANetMedical
    python optimize_hyperparams.py --model MARRNetMedical --trials 40 --epochs 15
    python optimize_hyperparams.py --model CSANetMedical --storage sqlite:///optuna.db
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import yaml

warnings.filterwarnings("ignore")

# ─── OFFLINE CACHE (debe ir antes de los imports de torch) ──────────────────────

def setup_offline_cache():
    cache_dir = Path(__file__).parent.absolute() / "pretrained_models_cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

setup_offline_cache()

# ─── IMPORTS ────────────────────────────────────────────────────────────────────

try:
    import optuna
    import optuna.integration
except ImportError:
    print("ERROR: Optuna no instalado. Ejecuta: pip install optuna")
    sys.exit(1)

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).parent / "src"))

from src.data.augmentation import get_train_augmentation, get_val_augmentation
from src.data.dataset import MedicalImageDataset
from src.models.architectures.csanet_medical import CSANetMedical
from src.models.architectures.marrnet_medical import MARRNetMedical
from src.training.loss_functions import TotalLoss

# ─── CONFIGURACIÓN GLOBAL ───────────────────────────────────────────────────────

DATA_CONFIG = {
    "train_dir":     "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/train",
    "val_dir":       "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/val",
    "num_classes":   5,
    "class_weights": [1.0, 2.0, 1.5, 1.2, 1.0],
    "batch_size":    4,
    "num_workers":   2,
}

OPTIM_CONFIG = {
    "n_trials":            30,
    "epochs_per_trial":    10,
    "limit_train_batches": 50,  # batches por epoca durante busqueda
    "limit_val_batches":   20,  # batches de validacion por trial
}

# ─── ESPACIO DE BUSQUEDA ────────────────────────────────────────────────────────
# "log_float" → escala logaritmica (learning_rate, weight_decay)
# "float"     → escala lineal

SEARCH_SPACE = {
    "learning_rate":     ("log_float", 1e-6,  1e-4),
    "weight_decay":      ("log_float", 1e-7,  1e-5),
    "alpha":             ("float",     0.1,   0.8),
    "gamma":             ("float",     0.3,   0.95),
    "lambda_attention":  ("float",     0.01,  0.15),
    "gradient_clipping": ("float",     0.1,   2.0),
}

# ─── LIGHTNING MODULE ───────────────────────────────────────────────────────────

class OptimLightningModel(pl.LightningModule):
    """
    Wrapper liviano para la busqueda. Recibe hiperparametros de Optuna
    e instancia el modelo real (CSANetMedical o MARRNetMedical) con ellos.
    """

    def __init__(self, model_name: str, hparams: dict, class_weights: list = None):
        super().__init__()
        self.save_hyperparameters()
        self._hp = hparams
        self._model_name = model_name

        num_classes = DATA_CONFIG["num_classes"]
        alpha = hparams["alpha"]
        gamma = hparams["gamma"]

        if model_name == "CSANetMedical":
            self.model = CSANetMedical(num_classes=num_classes, alpha=alpha, gamma=gamma)
        elif model_name == "MARRNetMedical":
            self.model = MARRNetMedical(num_classes=num_classes, alpha=alpha, gamma=gamma)
        else:
            raise ValueError(f"Modelo no soportado: {model_name}")

        self.loss_fn = TotalLoss(
            class_weights=class_weights,
            lambda_attention=hparams["lambda_attention"],
            label_smoothing=0.1,
        )

    def _shared_step(self, batch):
        images, priors, labels = batch

        # Asegurar forma [B, 1, H, W] en el prior
        if priors.dim() == 3:
            priors = priors.unsqueeze(1)
        priors = priors.float()

        if torch.isnan(images).any() or torch.isinf(images).any():
            return None

        logits, attention_maps = self.model(images, priors)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            return None

        loss, cls_loss, att_loss = self.loss_fn(logits, labels, attention_maps, priors)

        if torch.isnan(loss) or torch.isinf(loss):
            return None

        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()

        return loss, acc

    def training_step(self, batch, batch_idx):
        result = self._shared_step(batch)
        if result is None:
            return None
        loss, acc = result
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc",  acc,  on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        result = self._shared_step(batch)
        if result is None:
            return None
        loss, acc = result
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc",  acc,  on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self._hp["learning_rate"],
            weight_decay=self._hp["weight_decay"],
            eps=1e-8,
            amsgrad=True,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }

# ─── DATA ──────────────────────────────────────────────────────────────────────

def get_loaders() -> tuple:
    """
    Carga datasets una sola vez. Se reutilizan en todos los trials.
    MedicalImageDataset genera el anatomical prior automaticamente,
    necesario para que lambda_attention tenga efecto real durante la busqueda.
    """
    train_dataset = MedicalImageDataset(
        data_dir=DATA_CONFIG["train_dir"],
        transform=get_train_augmentation(),
        return_anatomical_prior=True,
    )
    val_dataset = MedicalImageDataset(
        data_dir=DATA_CONFIG["val_dir"],
        transform=get_val_augmentation(),
        return_anatomical_prior=True,
    )

    loader_kwargs = dict(
        batch_size=DATA_CONFIG["batch_size"],
        num_workers=DATA_CONFIG["num_workers"],
        pin_memory=True,
    )

    train_loader = DataLoader(train_dataset, shuffle=True,  drop_last=True, **loader_kwargs)
    val_loader   = DataLoader(val_dataset,   shuffle=False, **loader_kwargs)

    return train_loader, val_loader

# ─── OBJECTIVE ─────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial, model_name: str,
              train_loader: DataLoader, val_loader: DataLoader) -> float:
    """
    Funcion objetivo que Optuna llama en cada trial.
    1. Optuna propone hiperparametros segun su modelo probabilistico.
    2. Se entrena el modelo unas pocas epocas.
    3. Se devuelve val_loss → Optuna lo minimiza.
    """

    hparams = {}
    for name, (kind, lo, hi) in SEARCH_SPACE.items():
        if kind == "log_float":
            hparams[name] = trial.suggest_float(name, lo, hi, log=True)
        else:
            hparams[name] = trial.suggest_float(name, lo, hi)

    pl.seed_everything(42, workers=True)

    model = OptimLightningModel(
        model_name=model_name,
        hparams=hparams,
        class_weights=DATA_CONFIG["class_weights"],
    )

    # Cancela el trial si val_loss es peor que la mediana de los anteriores
    pruning_callback = optuna.integration.PyTorchLightningPruningCallback(
        trial, monitor="val_loss"
    )

    trainer = pl.Trainer(
        max_epochs=OPTIM_CONFIG["epochs_per_trial"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=32,
        gradient_clip_val=hparams["gradient_clipping"],
        gradient_clip_algorithm="norm",
        limit_train_batches=OPTIM_CONFIG["limit_train_batches"],
        limit_val_batches=OPTIM_CONFIG["limit_val_batches"],
        callbacks=[pruning_callback],
        enable_checkpointing=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        logger=False,
        deterministic=False,  # Desactivado para mayor velocidad en busqueda
    )

    try:
        trainer.fit(model, train_loader, val_loader)
    except optuna.exceptions.TrialPruned:
        raise  # Optuna necesita recibir esta excepcion
    except Exception as e:
        print(f"  [Trial {trial.number}] Error: {e}")
        return float("inf")

    val_loss = trainer.callback_metrics.get("val_loss", torch.tensor(float("inf")))
    return float(val_loss)

# ─── GUARDAR RESULTADOS ─────────────────────────────────────────────────────────

def save_best_config(study: optuna.Study, model_name: str,
                     output_dir: str = "experiments/optuna") -> Path:
    """
    Escribe los mejores hiperparametros como YAML listo para usar
    en el entrenamiento completo.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    best = study.best_params

    config = {
        "paths": {
            "train_dir":  DATA_CONFIG["train_dir"],
            "val_dir":    DATA_CONFIG["val_dir"],
            "test_dir":   DATA_CONFIG["train_dir"].replace("/train", "/test"),
            "output_dir": "./experiments",
        },
        "dataset": {
            "num_classes":   DATA_CONFIG["num_classes"],
            "class_weights": DATA_CONFIG["class_weights"],
        },
        "model": {
            "name":              model_name,
            "attention_alpha":   round(best["alpha"], 6),
            "attention_gamma":   round(best["gamma"], 6),
            "unfreeze_batch_norm": True,
        },
        "training": {
            "learning_rate":           round(best["learning_rate"], 10),
            "weight_decay":            round(best["weight_decay"], 10),
            "gradient_clipping":       round(best["gradient_clipping"], 4),
            "optimizer":               "adamw",
            "batch_size":              DATA_CONFIG["batch_size"],
            "num_epochs":              100,
            "mixed_precision":         False,
            "accumulate_grad_batches": 2,
            "val_check_interval":      0.5,
            "scheduler":               "reduce_on_plateau",
            "scheduler_params": {
                "mode": "min", "factor": 0.5,
                "patience": 5, "min_lr": 1e-7, "verbose": True,
            },
            "early_stopping": {"patience": 10, "min_delta": 0.001},
        },
        "loss": {
            "lambda_attention": round(best["lambda_attention"], 6),
            "label_smoothing":  0.1,
            "dice_smooth":      1e-6,
        },
        "hardware": {
            "device": "cuda", "num_workers": 2,
            "pin_memory": True, "persistent_workers": False,
        },
        "stability": {
            "check_finite": True, "detect_anomaly": False,
            "nan_to_num": True, "gradient_clip_algorithm": "norm",
            "optimizer_eps": 1e-8, "amsgrad": True,
        },
        "reproducibility": {"seed": 42, "deterministic": True, "benchmark": False},
        "monitoring": {
            "log_every_n_steps": 50, "save_top_k": 3, "save_last": True,
        },
        "experiment_suffix": f"optuna_{model_name.lower()}",
        "_optuna_best_val_loss": round(study.best_value, 6),
        "_optuna_trials_completed": len([
            t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ]),
    }

    out_path = Path(output_dir) / f"best_{model_name.lower()}.yaml"
    with open(out_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    return out_path

# ─── REPORTE ────────────────────────────────────────────────────────────────────

def print_report(study: optuna.Study, model_name: str):
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    best      = study.best_params

    print("\n" + "=" * 60)
    print(f"RESULTADO FINAL — {model_name}")
    print("=" * 60)
    print(f"  Trials completados : {len(completed)}")
    print(f"  Trials podados     : {len(pruned)}")
    print(f"  Mejor val_loss     : {study.best_value:.6f}  (Trial #{study.best_trial.number})")
    print("\n  Mejores hiperparametros:")
    for k, v in best.items():
        print(f"    {k:22s}: {v:.8f}" if isinstance(v, float) else f"    {k:22s}: {v}")

    sorted_trials = sorted(completed, key=lambda t: t.value)[:3]
    print("\n  Top 3 trials:")
    for i, t in enumerate(sorted_trials):
        print(f"    #{i+1}  Trial {t.number:3d}  val_loss={t.value:.6f}")

# ─── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bayesian Hyperparameter Optimization — CSANetMedical / MARRNetMedical"
    )
    parser.add_argument(
        "--model", choices=["CSANetMedical", "MARRNetMedical"], required=True,
        help="Modelo a optimizar",
    )
    parser.add_argument(
        "--trials", type=int, default=OPTIM_CONFIG["n_trials"],
        help="Numero de trials (default: 30)",
    )
    parser.add_argument(
        "--epochs", type=int, default=OPTIM_CONFIG["epochs_per_trial"],
        help="Epocas por trial (default: 10)",
    )
    parser.add_argument(
        "--limit-train-batches", type=int, default=OPTIM_CONFIG["limit_train_batches"],
        help="Batches por epoca de entrenamiento (default: 50)",
    )
    parser.add_argument(
        "--limit-val-batches", type=int, default=OPTIM_CONFIG["limit_val_batches"],
        help="Batches de validacion por trial (default: 20)",
    )
    parser.add_argument(
        "--storage", type=str, default=None,
        help="URL Optuna para reanudar (ej: sqlite:///optuna.db)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="experiments/optuna",
        help="Directorio de salida del YAML con mejores hiperparametros",
    )
    args = parser.parse_args()

    OPTIM_CONFIG["n_trials"]            = args.trials
    OPTIM_CONFIG["epochs_per_trial"]    = args.epochs
    OPTIM_CONFIG["limit_train_batches"] = args.limit_train_batches
    OPTIM_CONFIG["limit_val_batches"]   = args.limit_val_batches

    print(f"Bayesian Optimization — {args.model}")
    print(f"Trials: {args.trials}  |  Epocas/trial: {args.epochs}")
    print(f"Batches/epoca → train: {args.limit_train_batches}  val: {args.limit_val_batches}")
    if args.storage:
        print(f"Storage: {args.storage}  (reanudable si se interrumpe)")
    print("=" * 60)

    # Datos cargados una sola vez, reutilizados en todos los trials
    print("Cargando datasets...")
    train_loader, val_loader = get_loaders()

    study_name = f"optuna_{args.model.lower()}"
    sampler = optuna.samplers.TPESampler(seed=42)
    # No pode antes del trial 5 ni antes de la epoca 3
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)

    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=args.storage,
        load_if_exists=True,
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study.optimize(
        lambda trial: objective(trial, args.model, train_loader, val_loader),
        n_trials=args.trials,
        show_progress_bar=True,
    )

    print_report(study, args.model)
    out_path = save_best_config(study, args.model, args.output_dir)
    print(f"\nConfig guardado: {out_path}")
    print(f"Usar en entrenamiento completo con: --config {out_path}")


if __name__ == "__main__":
    main()
