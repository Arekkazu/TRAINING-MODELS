# src/models/architectures/marrnet_medical.py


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
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from ..attention.anatomical_attention import AnatomicalAttentionModule # Asumiendo que está bien importado

class MARRNetMedical(nn.Module):
    """
    MARRNetMedical - Multi-scale Attention Retinal Network con atención anatómica.
    Basado en EfficientNet-B2 con atención en puntos específicos.
    """
    def __init__(self, num_classes=5, alpha=0.5, gamma=0.8):
        super().__init__()

        # Cargar EfficientNet-B2 preentrenado
        weights = EfficientNet_B2_Weights.DEFAULT
        backbone_full = efficientnet_b2(weights=weights)
        self.features = backbone_full.features

        # Congelar BatchNorm si es necesario
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # --- Definir puntos de inserción de atención ---
        # Basado en la arquitectura real de EfficientNet-B2 (verificación previa)
        # features[2]: ~56 canales (resolución intermedia baja)
        # features[4]: ~160 canales (resolución intermedia media)
        # features[5]: ~272 canales (resolución intermedia alta)
        # Asumiendo que estos son buenos puntos para atención multi-escala
        # --- Puntos de inserción CORRECTOS para EfficientNet-B2 ---
        self.attention_indices = [2, 4, 5] # Ajusta según la salida del script de verificación
        
        # --- Canales de salida REALES de EfficientNet-B2 ---
        # Estos valores DEBEN coincidir con la salida del script de arriba.
        channels_at_indices = {2: 24, 4: 88, 5: 120}

        self.attention_modules = nn.ModuleDict()
        for idx in self.attention_indices:
            in_ch = channels_at_indices[idx]
            self.attention_modules[str(idx)] = AnatomicalAttentionModule(
                in_channels=in_ch,
                alpha=alpha,
                gamma=gamma
            )
        # --- FIN Inicialización ---

        # Cabeza de clasificación
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(1408, 512), # 1408 es el tamaño de salida de EfficientNet-B2
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, anatomical_prior=None):
        attention_maps = {}

        for i, block in enumerate(self.features):
            x = block(x)

            if i in self.attention_indices and anatomical_prior is not None:
                # Aplicar el módulo de atención ya inicializado con los canales correctos
                # El módulo espera un tensor con el número de canales con los que se inicializó
            # CORREGIDO: Usar el mismo nombre que en __init__
                x, att_map = self.attention_modules[str(i)](x, anatomical_prior)
                attention_maps[str(i)] = att_map
            # Si anatomical_prior es None, no se aplica la atención anatómica, solo el backbone

        # Clasificación final
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        return logits, attention_maps # Devolver también los mapas de atención si se desea visualizarlos
