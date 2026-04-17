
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
from torchvision.models import EfficientNet_B5_Weights, efficientnet_b5

from ...utils.reproducibility import set_seed
from ..attention.anatomical_attention import AnatomicalAttentionModule


class CSANetLarge(nn.Module):
    """
    CSANetLarge - CSANet con backbone EfficientNet-B5.
    """

    def __init__(self, num_classes=5, attention_points=None, alpha=0.5, gamma=0.8):
        super().__init__()
        set_seed(42)

        if attention_points is None:
            # Puntos de inserción aproximados para EfficientNet-B5
            # features[4] (~48 canales), features[9] (~80 canales), features[16] (~176 canales)
            self.attention_indices = [4, 9, 16]
        else:
            self.attention_indices = attention_points

        weights = EfficientNet_B5_Weights.DEFAULT
        backbone_full = efficientnet_b5(weights=weights)
        self.features = backbone_full.features

        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # Asumiendo canales para índices en EfficientNet-B5
        channels_at_indices = {4: 48, 9: 80, 16: 176}
        self.attention_modules = nn.ModuleDict()

        for idx in self.attention_indices:
            if idx in channels_at_indices:
                channels = channels_at_indices[idx]
                self.attention_modules[str(idx)] = AnatomicalAttentionModule(
                    channels, alpha=alpha, gamma=gamma
                )

        # Cabeza de clasificación (2048 es el tamaño de salida de EfficientNet-B5)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, anatomical_prior=None):
        attention_maps = {}

        for i, block in enumerate(self.features):
            x = block(x)

            if i in self.attention_indices and anatomical_prior is not None:
                x, att_map = self.attention_modules[str(i)](x, anatomical_prior)
                attention_maps[str(i)] = att_map

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        return logits, attention_maps
