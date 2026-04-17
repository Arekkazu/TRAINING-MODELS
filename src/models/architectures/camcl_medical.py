
# CONFIGURACIÓN AUTOMÁTICA OFFLINE - NO BORRAR
import os
from pathlib import Path

def setup_offline_cache():
    """Configurar cache offline para modelos preentrenados"""
    cache_dir = Path(__file__).parent.absolute() / "pretrained_models_cache"
    cache_dir.mkdir(exist_ok=True)

    # Configurar variables de entorno para usar cache local
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print(f"🔒 Cache offline configurado: {cache_dir}")
    return cache_dir

# Configurar cache offline ANTES de importar PyTorch
setup_offline_cache()
# FIN CONFIGURACIÓN OFFLINE


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121, DenseNet121_Weights

from ..attention.anatomical_attention import AnatomicalAttentionModule
from ...utils.reproducibility import set_seed


class CAMCLMedical(nn.Module):
    """
    CAMCLMedical - Class Activation Map + Contrastive Learning.
    Arquitectura dual con rama de clasificación y rama contrastiva.
    """

    def __init__(self, num_classes=5, alpha=0.5, gamma=0.8):
        super().__init__()
        set_seed(42)  # Garantizar reproducibility

        # Cargar DenseNet121 preentrenado
        weights = DenseNet121_Weights.DEFAULT
        backbone_full = densenet121(weights=weights)

        # Extraer la parte de features
        self.features = backbone_full.features

        # Congelar batch norm si es necesario para estabilidad
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # Capa de transición antes de la clasificación
        # DenseNet121 features termina con norm. final, relu y avgpool
        # No hay una capa fc intermedia antes de la salida final
        # Creamos nuestras propias capas de salida

        # Capa para generar CAM (Class Activation Map)
        # Se puede usar la salida de features antes del avgpool
        # o agregar una capa convolucional extra
        # Usaremos la salida de features directamente
        # DenseNet121 features -> norm5 -> ReLU -> AvgPool
        # La salida de features tiene 1024 canales
        self.cam_conv = nn.Conv2d(
            1024, num_classes, kernel_size=1
        )  # [B, num_classes, H, W]

        # Módulo de atención anatómica antes de la clasificación final
        self.anatomical_attention_module = AnatomicalAttentionModule(
            1024,  # Canales de la salida de features
            alpha=alpha,
            gamma=gamma,
        )

        # Cabeza de clasificación final
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

        # Cabeza de embedding para aprendizaje contrastivo
        self.projection_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),  # Dimensión del embedding contrastivo
        )

    def forward(self, x, anatomical_prior=None):
        # Forward pass a través de features
        x = self.features(x)  # [B, 1024, H, W]

        # Aplicar atención anatómica
        if anatomical_prior is not None:
            resized_prior = F.interpolate(
                anatomical_prior, size=x.shape[2:], mode="bilinear", align_corners=False
            )
            x, attention_map = self.anatomical_attention_module(x, resized_prior)
            attention_maps = {"pre_classification": attention_map}
        else:
            attention_maps = {}

        # Rama de clasificación
        # Generar CAM antes del avgpool
        cam_features = self.cam_conv(x)  # [B, num_classes, H, W]
        # Para la salida de clasificación
        cls_x = self.avgpool(x)  # [B, 1024, 1, 1]
        cls_x = torch.flatten(cls_x, 1)  # [B, 1024]
        cls_logits = self.classifier(cls_x)  # [B, num_classes]

        # Rama de aprendizaje contrastivo
        emb_x = self.avgpool(x)  # [B, 1024, 1, 1]
        emb_x = torch.flatten(emb_x, 1)  # [B, 1024]
        embeddings = self.projection_head(emb_x)  # [B, 128]

        # Salida: logits de clasificación, embeddings contrastivos, CAMs y mapas de atención
        return cls_logits, embeddings, cam_features, attention_maps
