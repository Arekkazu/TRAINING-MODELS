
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
from torchvision.models import ResNet50_Weights, resnet50

from ...utils.reproducibility import set_seed
from ..attention.anatomical_attention import AnatomicalAttentionModule


class AGCNNMedical(nn.Module):
    """
    AGCNNMedical - Attention-Guided CNN con Feature Pyramid y guía anatómica.
    Basado en ResNet50 con atención multi-nivel guiada anatómicamente.
    """

    def __init__(self, num_classes=5, alpha=0.5, gamma=0.8):
        super().__init__()
        set_seed(42)  # Garantizar reproducibilidad

        # Cargar ResNet50 preentrenado
        weights = ResNet50_Weights.DEFAULT
        backbone_full = resnet50(weights=weights)

        # Extraer bloques principales para acceso a features intermedios
        self.conv1 = backbone_full.conv1
        self.bn1 = backbone_full.bn1
        self.relu = backbone_full.relu
        self.maxpool = backbone_full.maxpool

        # Extraer capas residuales
        self.layer1 = backbone_full.layer1  # Salida: ~256 canales
        self.layer2 = backbone_full.layer2  # Salida: ~512 canales
        self.layer3 = backbone_full.layer3  # Salida: ~1024 canales
        self.layer4 = backbone_full.layer4  # Salida: ~2048 canales

        # FIXED: Do not freeze batch norm for training
        # for module in self.modules():
        #     if isinstance(module, nn.BatchNorm2d):
        #         module.eval()

        # Feature Pyramid: Obtener features de diferentes niveles
        # layer1: ~256 canales (resolución más alta)
        # layer2: ~512 canales (resolución media-alta)
        # layer3: ~1024 canales (resolución media-baja)
        # layer4: ~2048 canales (resolución más baja)

        # Definir módulos de atención para cada nivel de la pirámide
        # Asumiendo canales típicos de ResNet50 en capas intermedias
        pyramid_channels = [256, 512, 1024]  # Capas 1, 2, 3
        pyramid_names = ["layer1", "layer2", "layer3"]

        self.pyramid_attention_modules = nn.ModuleDict()
        for name, channels in zip(pyramid_names, pyramid_channels):
            self.pyramid_attention_modules[name] = AnatomicalAttentionModule(
                channels, alpha=alpha, gamma=gamma
            )

        # Capa de fusión adaptativa (ejemplo: concatenación ponderada)
        # Total de canales después de la concatenación: 256 + 512 + 1024 = 1792
        total_pyramid_channels = sum(pyramid_channels)
        self.fusion_conv = nn.Conv2d(total_pyramid_channels, 2048, kernel_size=1)
        self.fusion_bn = nn.BatchNorm2d(2048)

        # Cabeza de clasificación final
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),  # 2048 es el tamaño de salida de layer4
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, anatomical_prior=None):
        # Almacenar mapas de atención para visualización
        attention_maps = {}

        # Forward pass estándar de ResNet
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Procesamiento con atención en cada nivel de la pirámide
        x1 = self.layer1(x)  # ~256 canales
        x2 = self.layer2(x1)  # ~512 canales
        x3 = self.layer3(x2)  # ~1024 canales
        x4 = self.layer4(x3)  # ~2048 canales

        # Aplicar atención anatómica a features de la pirámide
        if anatomical_prior is not None:
            # Redimensionar prior al tamaño de cada feature map
            prior_l1 = F.interpolate(
                anatomical_prior,
                size=x1.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            prior_l2 = F.interpolate(
                anatomical_prior,
                size=x2.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            prior_l3 = F.interpolate(
                anatomical_prior,
                size=x3.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

            # Aplicar atención
            x1_att, att_map_l1 = self.pyramid_attention_modules["layer1"](x1, prior_l1)
            x2_att, att_map_l2 = self.pyramid_attention_modules["layer2"](x2, prior_l2)
            x3_att, att_map_l3 = self.pyramid_attention_modules["layer3"](x3, prior_l3)

            attention_maps.update(
                {"layer1": att_map_l1, "layer2": att_map_l2, "layer3": att_map_l3}
            )

            # Concatenar features atendidos y fusionar
            # Redimensionar para concatenar (asumiendo mismas resoluciones)
            # En ResNet, las resoluciones cambian: l1 > l2 > l3
            # Usaremos l3 como resolución base y upsampling para l1 y l2
            target_size = x3_att.shape[2:]
            x1_up = F.interpolate(
                x1_att, size=target_size, mode="bilinear", align_corners=False
            )
            x2_up = F.interpolate(
                x2_att, size=target_size, mode="bilinear", align_corners=False
            )

            x_fused = torch.cat(
                [x1_up, x2_up, x3_att], dim=1
            )  # [B, 256+512+1024, H, W]
            x_fused = self.fusion_conv(x_fused)
            x_fused = self.fusion_bn(x_fused)
            x_fused = F.relu(x_fused)

            # Verificar dimensiones antes de fusión residual
            if x_fused.shape == x4.shape:
                x_final = x_fused + x4  # Fusión residual simple
            else:
                # Si las dimensiones no coinciden, usar solo la fusión
                x_final = x_fused

        else:
            # Si no hay prior, usar features originales
            x_final = x4

        # Clasificación final
        x = self.avgpool(x_final)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        return logits, attention_maps
