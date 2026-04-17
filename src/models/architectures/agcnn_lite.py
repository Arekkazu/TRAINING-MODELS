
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
from torchvision.models import ResNet34_Weights, resnet34

from ...utils.reproducibility import set_seed
from ..attention.anatomical_attention import AnatomicalAttentionModule


class AGCNNLite(nn.Module):
    """
    AGCNNLite - Versión ligera de AG-CNN con ResNet34 y menos puntos de atención.
    Reducción de complejidad manteniendo capacidad multi-escala.
    Especificaciones según FASE 3: ~12.5M parámetros, ~2.1B FLOPs.

    CORRECCIONES CRÍTICAS APLICADAS:
    - Mixed Precision compatibility
    - Bias=True en todas las capas convolucionales
    - Manejo robusto de dimensiones
    - Estabilidad numérica
    """

    def __init__(self, num_classes=5, alpha=0.5, gamma=0.8):
        super().__init__()
        set_seed(42)  # Garantizar reproducibilidad

        # Cargar ResNet34 preentrenado (más ligero que ResNet50)
        weights = ResNet34_Weights.DEFAULT
        backbone_full = resnet34(weights=weights)

        # Extraer bloques principales para acceso a features intermedios
        self.conv1 = backbone_full.conv1
        self.bn1 = backbone_full.bn1
        self.relu = backbone_full.relu
        self.maxpool = backbone_full.maxpool

        # Extraer capas residuales (ResNet34 tiene menos canales que ResNet50)
        self.layer1 = backbone_full.layer1  # Salida: 64 canales
        self.layer2 = backbone_full.layer2  # Salida: 128 canales
        self.layer3 = backbone_full.layer3  # Salida: 256 canales
        self.layer4 = backbone_full.layer4  # Salida: 512 canales

        # Congelar batch norm para estabilidad
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # Feature Pyramid reducido: Solo 2 niveles para reducir complejidad
        # Canales verificados para ResNet34
        pyramid_channels = [128, 256]  # Solo capas 2 y 3
        pyramid_names = ["layer2", "layer3"]

        self.pyramid_attention_modules = nn.ModuleDict()
        for name, channels in zip(pyramid_names, pyramid_channels):
            self.pyramid_attention_modules[name] = AnatomicalAttentionModule(
                channels,
                alpha=alpha,
                gamma=gamma,
                reduction_ratio=8,  # Mayor reducción para eficiencia
            )

        # Capa de fusión más simple con CORRECCIÓN CRÍTICA
        # Total de canales después de la concatenación: 128 + 256 = 384
        total_pyramid_channels = sum(pyramid_channels)
        self.fusion_conv = nn.Conv2d(
            total_pyramid_channels,
            512,
            kernel_size=1,
            bias=True,  # ¡CRÍTICO para mixed precision!
        )
        self.fusion_bn = nn.BatchNorm2d(512)
        self.fusion_relu = nn.ReLU(inplace=False)  # inplace=False más estable

        # Cabeza de clasificación final
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.3),  # Menos dropout
            nn.Linear(256, num_classes, bias=True),  # ¡CRÍTICO: bias=True!
        )

        # Inicialización de pesos para estabilidad
        self._initialize_weights()

    def _initialize_weights(self):
        """Inicialización de pesos según mejores prácticas para mixed precision"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, anatomical_prior=None):
        # Almacenar mapas de atención para visualización
        attention_maps = {}

        # Forward pass estándar de ResNet con manejo robusto de dimensiones
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Procesamiento con atención en niveles reducidos
        x1 = self.layer1(x)  # 64 canales
        x2 = self.layer2(x1)  # 128 canales
        x3 = self.layer3(x2)  # 256 canales
        x4 = self.layer4(x3)  # 512 canales

        # Aplicar atención anatómica solo a 2 niveles (reducido)
        if anatomical_prior is not None:
            # Redimensionar prior al tamaño de cada feature map con manejo robusto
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

            # Aplicar atención solo en layer2 y layer3
            x2_att, att_map_l2 = self.pyramid_attention_modules["layer2"](x2, prior_l2)
            x3_att, att_map_l3 = self.pyramid_attention_modules["layer3"](x3, prior_l3)

            attention_maps.update({"layer2": att_map_l2, "layer3": att_map_l3})

            # Concatenar features atendidos con manejo robusto de dimensiones
            # Usar x4 como resolución base para evitar problemas dimensionales
            target_size = x4.shape[2:]

            # Redimensionar con manejo de errores
            try:
                x2_up = F.interpolate(
                    x2_att, size=target_size, mode="bilinear", align_corners=False
                )
                x3_up = F.interpolate(
                    x3_att, size=target_size, mode="bilinear", align_corners=False
                )
            except RuntimeError as e:
                print(
                    f"Warning: Error en interpolación, usando features originales: {e}"
                )
                x2_up = F.adaptive_avg_pool2d(x2_att, target_size)
                x3_up = F.adaptive_avg_pool2d(x3_att, target_size)

            # Concatenar y fusionar
            x_fused = torch.cat([x2_up, x3_up], dim=1)  # [B, 128+256, H, W]
            x_fused = self.fusion_conv(x_fused)
            x_fused = self.fusion_bn(x_fused)
            x_fused = self.fusion_relu(x_fused)

            # Redimensionar la fusión para que coincida con x4 (manejo robusto)
            if x_fused.shape[2:] != x4.shape[2:]:
                x_fused = F.interpolate(
                    x_fused, size=x4.shape[2:], mode="bilinear", align_corners=False
                )

            # Fusión residual con layer4
            x_final = x_fused + x4

        else:
            # Si no hay prior, usar features originales
            x_final = x4

        # Clasificación final con manejo de NaN/Inf
        x = self.avgpool(x_final)
        x = torch.flatten(x, 1)

        # Aplicar clamp para estabilidad numérica
        x = torch.clamp(x, min=-10.0, max=10.0)

        logits = self.classifier(x)

        return logits, attention_maps

    def get_model_info(self):
        """Retorna información del modelo para logging"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "model_name": "AGCNNLite",
            "backbone": "ResNet34",
            "total_params": total_params,
            "trainable_params": trainable_params,
            "attention_points": 2,
            "pyramid_levels": ["layer2", "layer3"],
        }
