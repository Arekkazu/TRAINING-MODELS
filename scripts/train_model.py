# scripts/train_model.py

import os
import sys
from pathlib import Path


# CONFIGURACIÓN AUTOMÁTICA DE CACHE OFFLINE
def setup_offline_cache():
    """Configurar cache offline para modelos preentrenados"""
    cache_dir = Path("./pretrained_models_cache").absolute()

    # Crear directorio si no existe
    cache_dir.mkdir(exist_ok=True)

    # Configurar variables de entorno para usar cache local
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)

    print(f"🔒 Cache offline configurado: {cache_dir}")

    # Verificar si el cache tiene contenido
    if not list(cache_dir.glob("*")):
        print("⚠️  Cache vacío. Ejecuta: python download_pretrained_models.py")
    else:
        print("✅ Cache offline listo para usar")

    return cache_dir


# Configurar cache offline ANTES de importar PyTorch
setup_offline_cache()

# Add the project root to Python path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import inspect
import os

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from src.anatomical_maps.gaussian_generator import (
    generate_anatomical_prior_map,
)  # Para generar priors
from src.data.dataloaders import (
    get_data_loaders,
)  # Importar la función de dataloaders
from src.models.factory import get_model  # Importar la fábrica
from src.training.loss_functions import TotalLoss
from src.utils.reproducibility import configure_deterministic, set_seed


# --- NUEVA FUNCIÓN: Carga de datos desde un directorio ---
def load_dataset_paths(data_dir):
    """
    Carga rutas de imágenes y etiquetas desde UN directorio (e.g., train, val, test).
    data_dir: Directorio raíz (e.g., 'path/to/train')
    Devuelve: dict con 'image_paths' y 'labels'
    """
    image_paths = []
    labels = []

    for class_name in sorted(os.listdir(data_dir)):
        class_dir = os.path.join(data_dir, class_name)
        if os.path.isdir(class_dir):
            try:
                class_label = int(
                    class_name
                )  # Asumiendo que el nombre del directorio es la etiqueta
            except ValueError:
                continue  # Saltar si no es un número

            for image_name in os.listdir(class_dir):
                if image_name.lower().endswith((".png", ".jpg", ".jpeg")):
                    image_path = os.path.join(class_dir, image_name)
                    image_paths.append(image_path)
                    labels.append(class_label)

    return {"image_paths": image_paths, "labels": labels}


# --- FIN NUEVA FUNCIÓN ---


# Clase LightningModule actualizada para usar la fábrica y dataloaders
class LightningModel(pl.LightningModule):
    def __init__(
        self,
        model_name,
        model_kwargs,
        loss_kwargs,
        learning_rate=1e-4,
        image_height=1024,
        image_width=708,
    ):
        super().__init__()
        # Instanciar modelo usando la fábrica
        from src.models.factory import MODEL_REGISTRY

        model_class = MODEL_REGISTRY[model_name]
        # Obtener los nombres de los parámetros del __init__ del modelo
        model_init_params = inspect.signature(model_class.__init__).parameters
        # Filtrar model_kwargs para mantener solo los que el modelo acepta
        filtered_model_kwargs = {
            k: v for k, v in model_kwargs.items() if k in model_init_params
        }
        # Instanciar el modelo con los argumentos filtrados
        self.model = model_class(**filtered_model_kwargs)
        # --- FIN DE LA NUEVA LÓGICA ---
        self.loss_fn = TotalLoss(**loss_kwargs)
        self.learning_rate = learning_rate
        self.image_height = image_height
        self.image_width = image_width

    def forward(self, x, anatomical_prior=None):
        return self.model(x, anatomical_prior)

    def training_step(self, batch, batch_idx):
        x, y = batch
        # Generar prior anatómico para el batch
        # En la práctica, esto podría ser precalculado o basado en landmarks detectados
        # Aquí lo generamos dinámicamente para el tamaño del batch
        batch_size = x.shape[0]
        anatomical_prior = generate_anatomical_prior_map(
            height=self.image_height, width=self.image_width, device=x.device
        ).expand(batch_size, -1, -1, -1)  # [B, 1, H, W]

        if hasattr(self.model, "forward"):  # Asumiendo modelo estándar
            output = self.model(x, anatomical_prior)
            # Manejar diferentes tipos de salida según el modelo
            if "CAMCL" in self.model.__class__.__name__:
                # CAMCL retorna (logits, embeddings, cam_features, attention_maps)
                y_pred, embeddings, cam_features, attention_maps = output
            else:
                # Modelos estándar retornan (logits, attention_maps)
                y_pred, attention_maps = output
        else:
            y_pred = self.model(x)  # Modelo baseline sin atención
            attention_maps = None

        loss, cls_loss, att_loss = self.loss_fn(
            y_pred, y, attention_maps, anatomical_prior
        )
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_cls_loss", cls_loss, on_step=True, on_epoch=True)
        self.log("train_att_loss", att_loss, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        batch_size = x.shape[0]
        anatomical_prior = generate_anatomical_prior_map(
            height=self.image_height, width=self.image_width, device=x.device
        ).expand(batch_size, -1, -1, -1)

        if hasattr(self.model, "forward"):
            output = self.model(x, anatomical_prior)
            # Manejar diferentes tipos de salida según el modelo
            if "CAMCL" in self.model.__class__.__name__:
                # CAMCL retorna (logits, embeddings, cam_features, attention_maps)
                y_pred, embeddings, cam_features, attention_maps = output
            else:
                # Modelos estándar retornan (logits, attention_maps)
                y_pred, attention_maps = output
        else:
            y_pred = self.model(x)
            attention_maps = None

        loss, cls_loss, att_loss = self.loss_fn(
            y_pred, y, attention_maps, anatomical_prior
        )
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-6,
            eps=1e-8,
            amsgrad=True,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "frequency": 1,
            },
        }


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print("Configuración cargada por Hydra:")
    print(OmegaConf.to_yaml(cfg))  # Imprime toda la configuración cargada

    print("\nIntentando acceder a cfg.dataset...")
    try:
        print(f"cfg.dataset = {cfg.dataset}")
        print(
            f"cfg.dataset.keys() = {list(cfg.dataset.keys())}"
        )  # Imprime claves dentro de cfg.dataset
    except Exception as e:
        print(f"Error al acceder a cfg.dataset: {e}")

    print("\nIntentando acceder a cfg.dataset.paths...")
    try:
        train_dir = cfg.dataset.paths.train_dir  # Línea original que falla
        print(f"cfg.dataset.paths.train_dir = {train_dir}")
    except Exception as e:
        print(f"Error al acceder a cfg.dataset.paths.train_dir: {e}")

    train_data_paths = load_dataset_paths(cfg.paths.train_dir)  # <-- CORRECTO
    val_data_paths = load_dataset_paths(cfg.paths.val_dir)  # <-- CORRECTO
    test_data_paths = load_dataset_paths(cfg.paths.test_dir)  # <-- CORRECTO

    train_loader, val_loader, test_loader = get_data_loaders(
        train_data_paths,
        val_data_paths,
        test_data_paths,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.hardware.num_workers,
    )

    if train_loader is None or val_loader is None:
        print(
            "ERROR: No se pudieron cargar los dataloaders. Verifica la implementación de load_dataset_paths y get_data_loaders, y las rutas en config/dataset.yaml."
        )
        return
    # --- FIN INTEGRACIÓN ---

    print("Inicializando modelo...")
    model_name = cfg.model.name  # Usar cfg para elegir modelo, ej. "CSANetMedical"
    model_kwargs = {
        "num_classes": cfg.dataset.num_classes,
        "alpha": cfg.model.attention_alpha,  # Usar cfg
        "gamma": cfg.model.attention_gamma,  # Usar cfg
        # Puedes pasar otros args específicos si los defines en config
        # Por ejemplo, si CSANetMedical acepta 'attention_points':
        # 'attention_points': cfg.model.attention_points, # Si lo defines en config
    }
    loss_kwargs = {
        "class_weights": cfg.dataset.class_weights,
        "lambda_attention": cfg.loss.lambda_attention,  # Usar cfg
    }

    lightning_model = LightningModel(
        model_name=model_name,
        model_kwargs=model_kwargs,
        loss_kwargs=loss_kwargs,
        learning_rate=cfg.training.learning_rate,
        image_height=cfg.dataset.image_size[0],
        image_width=cfg.dataset.image_size[1],
    )

    print("Configurando entrenamiento...")
    # Crear directorio para este experimento
    exp_dir = os.path.join(
        cfg.paths.output_dir, f"exp_{model_name}_{cfg.experiment_suffix}"
    )
    os.makedirs(exp_dir, exist_ok=True)

    logger = TensorBoardLogger(exp_dir, name="tb_logs")
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=cfg.training.early_stopping.patience,
        verbose=True,
        mode="min",
    )
    exp_dir = os.path.join(
        cfg.paths.output_dir, f"exp_{model_name}_{cfg.experiment_suffix}"
    )
    os.makedirs(exp_dir, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(exp_dir, "checkpoints"),
        filename="epoch={epoch:02d}-val_loss={val_loss:.4f}",
        monitor="val_loss",
        save_top_k=3,  # Guarda los 3 mejores
        mode="min",
        save_last=True,  # Guarda el último (para reanudar)
        verbose=True,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(exp_dir, "checkpoints"),
        filename="epoch={epoch:02d}-val_loss={val_loss:.4f}",
        monitor="val_loss",
        save_top_k=3,  # Guarda los 3 mejores
        mode="min",
        save_last=True,  # Guarda el último (para reanudar)
        verbose=True,
    )
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=10,  # Detiene si no mejora en 10 épocas
        verbose=True,
        mode="min",
    )
    trainer = Trainer(
        max_epochs=cfg.training.num_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=TensorBoardLogger(exp_dir, name="tb_logs"),
        callbacks=[checkpoint_callback, early_stop_callback],  # <-- AQUÍ
        precision=32,  # Force 32-bit precision for stability
        gradient_clip_val=cfg.training.gradient_clipping,
        deterministic=cfg.reproducibility.deterministic,
        benchmark=cfg.reproducibility.benchmark,
    )

    print(f"Iniciando entrenamiento de {model_name}...")
    trainer.fit(lightning_model, train_loader, val_loader)
    print("Entrenamiento completado.")


if __name__ == "__main__":
    main()
