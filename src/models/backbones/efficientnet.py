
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
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights


def get_efficientnet_b3(pretrained=True):
    """
    Obtiene EfficientNet-B3 preentrenado o no.
    """
    if pretrained:
        weights = EfficientNet_B3_Weights.DEFAULT
    else:
        weights = None

    model = efficientnet_b3(weights=weights)

    # Congelar batch norm si es necesario para estabilidad
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    return model.features  # Solo la parte de features, no la head de clasificación
