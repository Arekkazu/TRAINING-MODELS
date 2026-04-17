#!/usr/bin/env python3
"""
Script de entrenamiento para CAMCL (CAMCLMedical y CAMCLWide) usando configuración YAML
Adaptado de la configuración existente pero optimizado para arquitecturas CAMCL
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))


# CONFIGURACIÓN AUTOMÁTICA OFFLINE
def setup_offline_cache():
    """Configurar cache offline para modelos preentrenados"""
    cache_dir = Path(__file__).parent.absolute() / "pretrained_models_cache"
    cache_dir.mkdir(exist_ok=True)

    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return cache_dir


setup_offline_cache()

try:
    import albumentations as A
    import pytorch_lightning as pl
    import torch
    import torch.nn as nn
    from albumentations.pytorch import ToTensorV2
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from pytorch_lightning.loggers import TensorBoardLogger
    from torch.utils.data import DataLoader

    from src.data.dataset import MedicalImageDataset, get_class_weights

    # Importar modelos CAMCL
    from src.models.architectures.camcl_medical import CAMCLMedical
    from src.models.architectures.camcl_wide import CAMCLWide
    from src.training.loss_functions import TotalLoss
    from src.utils.reproducibility import set_seed

    DEPENDENCIES_OK = True

except ImportError as e:
    print(f"❌ Error importando dependencias: {e}")
    print(
        "Instala: pip install torch torchvision pytorch-lightning albumentations tensorboard"
    )
    DEPENDENCIES_OK = False


class CAMCLLightningModel(pl.LightningModule):
    """Wrapper de PyTorch Lightning para modelos CAMCL"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.save_hyperparameters()
        self.config = config

        # Determinar modelo CAMCL a usar
        model_name = config.get("model", {}).get("name", "CAMCLMedical")
        num_classes = config.get("dataset", {}).get("num_classes", 5)
        alpha = config.get("model", {}).get("attention_alpha", 0.5)
        gamma = config.get("model", {}).get("attention_gamma", 0.8)

        # Crear modelo CAMCL
        if model_name == "CAMCLWide":
            self.model = CAMCLWide(num_classes=num_classes, alpha=alpha, gamma=gamma)
            print(f"✅ Modelo creado: CAMCLWide (DenseNet-169 + Contrastive Learning)")
        else:
            self.model = CAMCLMedical(num_classes=num_classes, alpha=alpha, gamma=gamma)
            print(
                f"✅ Modelo creado: CAMCLMedical (DenseNet-121 + Contrastive Learning)"
            )

        # Configurar función de pérdida
        class_weights = config.get("dataset", {}).get("class_weights")
        if class_weights:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        lambda_attention = config.get("loss", {}).get("lambda_attention", 0.05)
        label_smoothing = config.get("loss", {}).get("label_smoothing", 0.0)

        self.loss_fn = TotalLoss(
            class_weights=class_weights,
            lambda_attention=lambda_attention,
            label_smoothing=label_smoothing,
        )

        # Métricas
        self.train_acc = pl.metrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = pl.metrics.Accuracy(task="multiclass", num_classes=num_classes)

        # Configuración de entrenamiento
        self.learning_rate = config.get("training", {}).get("learning_rate", 1e-5)
        self.weight_decay = config.get("training", {}).get("weight_decay", 1e-6)
        self.optimizer_name = config.get("training", {}).get("optimizer", "adamw")

        # Configuración del scheduler
        self.scheduler_config = config.get("training", {}).get("scheduler_params", {})

    def forward(self, x, anatomical_prior=None):
        return self.model(x, anatomical_prior)

    def training_step(self, batch, batch_idx):
        images, priors, labels = batch

        # Forward pass CAMCL
        outputs = self.model(images, priors)
        logits, embeddings, cam_features, attention_maps = outputs

        # Calcular pérdida
        loss_dict = self.loss_fn(
            logits=logits,
            labels=labels,
            attention_maps=attention_maps,
            embeddings=embeddings,
        )

        total_loss = loss_dict["total_loss"]

        # Métricas
        preds = torch.argmax(logits, dim=1)
        acc = self.train_acc(preds, labels)

        # Logging
        self.log("train_loss", total_loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        self.log("train_classification_loss", loss_dict.get("classification_loss", 0.0))
        self.log("train_attention_loss", loss_dict.get("attention_loss", 0.0))

        if "contrastive_loss" in loss_dict:
            self.log("train_contrastive_loss", loss_dict["contrastive_loss"])

        return total_loss

    def validation_step(self, batch, batch_idx):
        images, priors, labels = batch

        # Forward pass CAMCL
        outputs = self.model(images, priors)
        logits, embeddings, cam_features, attention_maps = outputs

        # Calcular pérdida
        loss_dict = self.loss_fn(
            logits=logits,
            labels=labels,
            attention_maps=attention_maps,
            embeddings=embeddings,
        )

        total_loss = loss_dict["total_loss"]

        # Métricas
        preds = torch.argmax(logits, dim=1)
        acc = self.val_acc(preds, labels)

        # Logging
        self.log("val_loss", total_loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        self.log("val_classification_loss", loss_dict.get("classification_loss", 0.0))
        self.log("val_attention_loss", loss_dict.get("attention_loss", 0.0))

        if "contrastive_loss" in loss_dict:
            self.log("val_contrastive_loss", loss_dict["contrastive_loss"])

        return total_loss

    def configure_optimizers(self):
        # Optimizer
        if self.optimizer_name.lower() == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                eps=self.config.get("stability", {}).get("optimizer_eps", 1e-8),
                amsgrad=self.config.get("stability", {}).get("amsgrad", True),
            )
        elif self.optimizer_name.lower() == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
        else:
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=0.9,
            )

        # Scheduler
        scheduler_name = self.config.get("training", {}).get(
            "scheduler", "reduce_on_plateau"
        )

        if scheduler_name == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=self.scheduler_config.get("mode", "min"),
                factor=self.scheduler_config.get("factor", 0.5),
                patience=self.scheduler_config.get("patience", 5),
                min_lr=self.scheduler_config.get("min_lr", 1e-7),
                verbose=self.scheduler_config.get("verbose", True),
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        return optimizer


def load_config(config_path: str) -> Dict[str, Any]:
    """Cargar configuración desde archivo YAML"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def create_camcl_config(
    base_config: Dict[str, Any], model_type: str = "CAMCLMedical"
) -> Dict[str, Any]:
    """Adaptar configuración base para CAMCL"""

    # Crear copia de la configuración
    camcl_config = base_config.copy()

    # Actualizar configuración del modelo
    camcl_config["model"]["name"] = model_type

    # Ajustar parámetros específicos para CAMCL
    if model_type == "CAMCLWide":
        # CAMCLWide es más grande, necesita ajustes
        camcl_config["training"]["batch_size"] = max(
            4, camcl_config["training"]["batch_size"] // 2
        )
        camcl_config["training"]["learning_rate"] = (
            camcl_config["training"]["learning_rate"] * 0.8
        )
        print("📊 CAMCLWide detectado: ajustando batch_size y learning_rate")

    # Configuración específica para contrastive learning
    if "loss" not in camcl_config:
        camcl_config["loss"] = {}

    # Asegurar que lambda_attention esté configurado apropiadamente para CAMCL
    if camcl_config["loss"].get("lambda_attention", 0) < 0.01:
        camcl_config["loss"]["lambda_attention"] = 0.05
        print("⚠️ Incrementando lambda_attention para CAMCL")

    return camcl_config


def get_transforms(config: Dict[str, Any]) -> Tuple[A.Compose, A.Compose]:
    """Crear transformaciones de entrenamiento y validación"""

    image_size = config.get("dataset", {}).get("image_size", [1024, 708])
    aug_config = config.get("augmentation", {})

    # Transformaciones de entrenamiento
    train_transforms = A.Compose(
        [
            A.Resize(height=image_size[0], width=image_size[1]),
            A.HorizontalFlip(p=aug_config.get("horizontal_flip_prob", 0.3)),
            A.VerticalFlip(p=aug_config.get("vertical_flip_prob", 0.1)),
            A.ColorJitter(
                brightness=aug_config.get("brightness_limit", 0.1),
                contrast=aug_config.get("contrast_limit", 0.1),
                saturation=aug_config.get("saturation_limit", 0.1),
                hue=aug_config.get("hue_limit", 0.05),
                p=0.5,
            ),
            A.ShiftScaleRotate(
                shift_limit=0.0625,
                scale_limit=0.1,
                rotate_limit=aug_config.get("rotate_limit", 5),
                p=aug_config.get("shift_scale_rotate_prob", 0.3),
            ),
            A.Blur(
                blur_limit=aug_config.get("blur_limit", 2),
                p=aug_config.get("blur_prob", 0.05),
            ),
            A.CLAHE(p=aug_config.get("clahe_prob", 0.05)),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    # Transformaciones de validación
    val_transforms = A.Compose(
        [
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    return train_transforms, val_transforms


def setup_data_loaders(config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]:
    """Configurar data loaders"""

    paths = config.get("paths", {})
    train_dir = paths.get("train_dir")
    val_dir = paths.get("val_dir")

    if not train_dir or not val_dir:
        raise ValueError(
            "train_dir y val_dir deben estar especificados en la configuración"
        )

    # Verificar que existan los directorios
    if not Path(train_dir).exists():
        raise FileNotFoundError(
            f"Directorio de entrenamiento no encontrado: {train_dir}"
        )
    if not Path(val_dir).exists():
        raise FileNotFoundError(f"Directorio de validación no encontrado: {val_dir}")

    # Obtener transformaciones
    train_transforms, val_transforms = get_transforms(config)

    # Crear datasets
    train_dataset = MedicalImageDataset(
        data_dir=train_dir,
        transform=train_transforms,
        return_anatomical_prior=True,  # CAMCL necesita prior anatómico
    )

    val_dataset = MedicalImageDataset(
        data_dir=val_dir, transform=val_transforms, return_anatomical_prior=True
    )

    # Configuración de data loaders
    batch_size = config.get("training", {}).get("batch_size", 8)
    num_workers = config.get("hardware", {}).get("num_workers", 2)
    pin_memory = config.get("hardware", {}).get("pin_memory", True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"📊 Dataset cargado:")
    print(f"   • Entrenamiento: {len(train_dataset)} imágenes")
    print(f"   • Validación: {len(val_dataset)} imágenes")
    print(f"   • Batch size: {batch_size}")

    return train_loader, val_loader


def setup_callbacks(config: Dict[str, Any], model_name: str) -> list:
    """Configurar callbacks de PyTorch Lightning"""

    output_dir = Path(config.get("paths", {}).get("output_dir", "./experiments"))
    experiment_name = f"{model_name}_{config.get('experiment_suffix', 'training')}"

    callbacks = []

    # ModelCheckpoint
    monitoring = config.get("monitoring", {})
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / experiment_name / "checkpoints",
        filename="{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=monitoring.get("save_top_k", 3),
        save_last=monitoring.get("save_last", True),
        every_n_epochs=monitoring.get("every_n_epochs", 1),
        verbose=True,
    )
    callbacks.append(checkpoint_callback)

    # EarlyStopping
    early_stopping_config = config.get("training", {}).get("early_stopping", {})
    if early_stopping_config:
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_config.get("patience", 10),
            min_delta=early_stopping_config.get("min_delta", 0.001),
            mode="min",
            verbose=True,
        )
        callbacks.append(early_stopping)

    # Learning Rate Monitor
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    callbacks.append(lr_monitor)

    return callbacks


def main():
    """Función principal de entrenamiento"""

    parser = argparse.ArgumentParser(description="Entrenar modelo CAMCL")
    parser.add_argument(
        "--config",
        type=str,
        default="config_safe.yaml",
        help="Ruta al archivo de configuración YAML",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["CAMCLMedical", "CAMCLWide"],
        default="CAMCLMedical",
        help="Tipo de modelo CAMCL a entrenar",
    )
    parser.add_argument(
        "--resume", type=str, help="Ruta al checkpoint para resumir entrenamiento"
    )
    args = parser.parse_args()

    print(
        "🏥 ENTRENAMIENTO CAMCL - Contrastive Attention Medical Classification Learning"
    )
    print("=" * 80)

    if not DEPENDENCIES_OK:
        print("❌ Dependencias faltantes. Instala los requerimientos primero.")
        return

    # Cargar configuración
    print(f"📋 Cargando configuración: {args.config}")
    try:
        base_config = load_config(args.config)
    except FileNotFoundError:
        print(f"❌ Archivo de configuración no encontrado: {args.config}")
        return
    except yaml.YAMLError as e:
        print(f"❌ Error en archivo YAML: {e}")
        return

    # Adaptar configuración para CAMCL
    config = create_camcl_config(base_config, args.model)

    # Configurar reproducibilidad
    seed = config.get("reproducibility", {}).get("seed", 42)
    set_seed(seed)

    print(f"🎯 Modelo seleccionado: {args.model}")
    print(f"🌱 Semilla: {seed}")

    # Configurar data loaders
    print("\n📊 Configurando datasets...")
    try:
        train_loader, val_loader = setup_data_loaders(config)
    except Exception as e:
        print(f"❌ Error configurando datos: {e}")
        return

    # Crear modelo
    print(f"\n🏗️ Creando modelo {args.model}...")
    model = CAMCLLightningModel(config)

    # Configurar callbacks
    callbacks = setup_callbacks(config, args.model)

    # Configurar logger
    output_dir = Path(config.get("paths", {}).get("output_dir", "./experiments"))
    experiment_name = f"{args.model}_{config.get('experiment_suffix', 'training')}"

    logger = TensorBoardLogger(save_dir=output_dir, name=experiment_name, version=None)

    # Configurar trainer
    training_config = config.get("training", {})
    hardware_config = config.get("hardware", {})
    stability_config = config.get("stability", {})

    trainer = pl.Trainer(
        max_epochs=training_config.get("num_epochs", 100),
        callbacks=callbacks,
        logger=logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=16 if training_config.get("mixed_precision", False) else 32,
        gradient_clip_val=training_config.get("gradient_clipping", 0.5),
        gradient_clip_algorithm=stability_config.get("gradient_clip_algorithm", "norm"),
        accumulate_grad_batches=training_config.get("accumulate_grad_batches", 1),
        val_check_interval=training_config.get("val_check_interval", 1.0),
        log_every_n_steps=config.get("monitoring", {}).get("log_every_n_steps", 50),
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        deterministic=config.get("reproducibility", {}).get("deterministic", True),
        detect_anomaly=stability_config.get("detect_anomaly", False),
    )

    print(f"\n⚡ Configuración del entrenador:")
    print(f"   • Épocas máximas: {training_config.get('num_epochs', 100)}")
    print(f"   • Dispositivo: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(
        f"   • Precisión: {16 if training_config.get('mixed_precision', False) else 32}-bit"
    )
    print(f"   • Gradient clipping: {training_config.get('gradient_clipping', 0.5)}")
    print(f"   • Directorio de salida: {output_dir / experiment_name}")

    # Entrenar modelo
    print(f"\n🚀 Iniciando entrenamiento...")
    print("=" * 80)

    try:
        if args.resume:
            print(f"🔄 Resumiendo desde checkpoint: {args.resume}")
            trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume)
        else:
            trainer.fit(model, train_loader, val_loader)

        print("\n🎉 ¡Entrenamiento completado exitosamente!")

        # Información del mejor modelo
        best_model_path = trainer.checkpoint_callback.best_model_path
        if best_model_path:
            print(f"🏆 Mejor modelo guardado en: {best_model_path}")

            # Exportar modelo para inferencia
            print(f"\n💾 Exportando modelo para inferencia...")
            best_model = CAMCLLightningModel.load_from_checkpoint(best_model_path)
            export_path = (
                output_dir / experiment_name / f"{args.model.lower()}_best.pth"
            )
            torch.save(best_model.model.state_dict(), export_path)
            print(f"✅ Modelo exportado: {export_path}")

            # Generar código de uso
            usage_code = f"""
# Código para usar el modelo entrenado:
import torch
from src.models.architectures.{args.model.lower().replace("camcl", "camcl_")} import {args.model}

# Cargar modelo
model = {args.model}(num_classes=5, alpha=0.5, gamma=0.8)
model.load_state_dict(torch.load('{export_path}'))
model.eval()

# Inferencia
# logits, embeddings, cam_features, attention_maps = model(image, prior)
            """

            with open(output_dir / experiment_name / "usage_example.py", "w") as f:
                f.write(usage_code)

            print(
                f"📝 Ejemplo de uso creado: {output_dir / experiment_name / 'usage_example.py'}"
            )

    except KeyboardInterrupt:
        print("\n⏹️ Entrenamiento interrumpido por el usuario")
    except Exception as e:
        print(f"\n❌ Error durante entrenamiento: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
