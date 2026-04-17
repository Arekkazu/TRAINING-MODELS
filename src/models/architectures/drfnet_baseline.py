# src/models/architectures/drfnet_baseline.py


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
import torch.nn as nn  # <-- Asegúrate de tener esta importación
from torchvision.models import ResNet34_Weights, resnet34


class DRFNetBaseline(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        # Cargar ResNet-34 preentrenado
        backbone = resnet34(weights=ResNet34_Weights.DEFAULT)
        # Extraer solo las capas de features
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        # Congelar batchnorm para estabilidad
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        # Cabeza de clasificación
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x, anatomical_prior=None):
        # Nota: anatomical_prior se ignora en este modelo de baseline, PERO se acepta como argumento
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        # Devolver una tupla (logits, attention_maps) para mantener la interfaz consistente
        # Como no hay mapas de atención, se devuelve un diccionario vacío.
        return logits, {}
