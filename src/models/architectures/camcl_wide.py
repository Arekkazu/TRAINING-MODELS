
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
from torchvision.models import DenseNet169_Weights, densenet169

from ...utils.reproducibility import set_seed
from ..attention.anatomical_attention import AnatomicalAttentionModule


class CAMCLWide(nn.Module):
    """
    CAMCLWide - Class Activation Map + Contrastive Learning versión ancha.
    Basado en DenseNet169 con mayor capacidad representacional y 2 puntos de atención.
    Especificaciones según FASE 3: ~15.7M parámetros, ~3.9B FLOPs.

    CORRECCIONES CRÍTICAS APLICADAS:
    - Mixed Precision compatibility con bias=True en todas las capas
    - Manejo robusto de canales de DenseNet169
    - Inicialización de pesos estable
    - Estabilidad numérica con clamps
    - Segmentación correcta de features de DenseNet
    """

    def __init__(self, num_classes=5, alpha=0.5, gamma=0.8):
        super().__init__()
        set_seed(42)  # Garantizar reproducibilidad

        # Cargar DenseNet169 preentrenado (más ancho que DenseNet121)
        weights = DenseNet169_Weights.DEFAULT
        backbone_full = densenet169(weights=weights)

        # Extraer la parte de features
        self.features = backbone_full.features

        # Congelar batch norm para estabilidad
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # --- Segmentación manual de features según estructura DenseNet169 ---
        # DenseNet169 estructura: conv0, norm0, relu0, pool0, denseblock1(4), transition1(5),
        # denseblock2(6), transition2(7), denseblock3(8), transition3(9), denseblock4(10), norm5(11)

        # Convertir features a lista para manipulación
        feature_layers = list(self.features.children())

        # Segmentar features de manera robusta
        # Segmento 1: Hasta después de transition2 (índice 7) -> ~256 canales
        self.features_early = nn.Sequential(
            *feature_layers[:8]
        )  # Hasta transition2 (inclusivo)

        # Segmento 2: denseblock3 + transition3 (índices 8-9) -> ~640 canales
        self.features_mid = nn.Sequential(
            *feature_layers[8:10]
        )  # denseblock3 + transition3

        # Segmento 3: denseblock4 + norm5 (índices 10-11) -> ~1664 canales
        self.features_late = nn.Sequential(*feature_layers[10:])  # denseblock4 + norm5

        # Canales verificados según resultados de verify_channels.py
        # after_transition_7: 256 canales (después de features_early)
        # after_transition_9: 640 canales (después de features_mid)
        # final: 1664 canales (después de features_late)
        mid_channels = 256  # Después de transition2
        late_channels = 1664  # Después de denseblock4 final

        # CORRECCIÓN CRÍTICA: Módulos de atención con bias=True
        self.attention_mid = AnatomicalAttentionModule(
            mid_channels, alpha=alpha, gamma=gamma, reduction_ratio=16
        )

        self.attention_late = AnatomicalAttentionModule(
            late_channels, alpha=alpha, gamma=gamma, reduction_ratio=16
        )

        # --- Capas de generación de CAM expandidas ---
        # CORRECCIÓN CRÍTICA: bias=True para mixed precision
        self.cam_conv_mid = nn.Conv2d(
            mid_channels, num_classes, kernel_size=1, bias=True
        )
        self.cam_conv_late = nn.Conv2d(
            late_channels, num_classes, kernel_size=1, bias=True
        )

        # Fusión de CAMs multi-escala
        self.cam_fusion = nn.Conv2d(
            num_classes * 2, num_classes, kernel_size=1, bias=True
        )

        # --- Cabeza de clasificación expandida ---
        # CORRECCIÓN CRÍTICA: bias=True en todas las capas lineales
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(late_channels, 1024, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.4),
            nn.Linear(1024, 512, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.3),
            nn.Linear(512, num_classes, bias=True),  # ¡CRÍTICO: bias=True!
        )

        # --- Cabeza de embedding contrastivo expandida ---
        # CORRECCIÓN CRÍTICA: bias=True en todas las capas
        self.projection_head = nn.Sequential(
            nn.Linear(late_channels, 1024, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.2),
            nn.Linear(1024, 512, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Linear(
                512, 256, bias=True
            ),  # ¡CRÍTICO: bias=True! Embedding más rico (128->256)
        )

        # --- Cabeza auxiliar para regularización ---
        # CORRECCIÓN CRÍTICA: bias=True en clasificador auxiliar
        self.aux_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(mid_channels, 256, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.3),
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
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, anatomical_prior=None):
        attention_maps = {}

        # --- Forward pass segmentado con atención y manejo robusto ---

        # Segmento temprano: hasta transition2
        x_early = self.features_early(x)  # [B, 256, H/4, W/4]

        # Primera atención (nivel medio) con manejo robusto
        if anatomical_prior is not None:
            try:
                resized_prior_mid = F.interpolate(
                    anatomical_prior,
                    size=x_early.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
                x_mid_att, att_map_mid = self.attention_mid(x_early, resized_prior_mid)
                attention_maps["mid_attention"] = att_map_mid
            except RuntimeError as e:
                print(
                    f"Warning: Error en atención media, usando features sin atención: {e}"
                )
                x_mid_att = x_early
        else:
            x_mid_att = x_early

        # CAM intermedio para explicabilidad multi-escala
        cam_mid = self.cam_conv_mid(x_mid_att)  # [B, num_classes, H/4, W/4]

        # Clasificador auxiliar para regularización con estabilidad numérica
        aux_logits = self.aux_classifier(x_mid_att)
        aux_logits = torch.clamp(
            aux_logits, min=-10.0, max=10.0
        )  # Estabilidad numérica

        # Segmento medio: denseblock3 + transition3
        x_mid = self.features_mid(x_mid_att)  # [B, 640, H/8, W/8]

        # Segmento tardío: denseblock4 + norm5
        x_late = self.features_late(x_mid)  # [B, 1664, H/8, W/8]

        # Segunda atención (pre-clasificación) con manejo robusto
        if anatomical_prior is not None:
            try:
                resized_prior_late = F.interpolate(
                    anatomical_prior,
                    size=x_late.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
                x_final, att_map_late = self.attention_late(x_late, resized_prior_late)
                attention_maps["pre_classification"] = att_map_late
            except RuntimeError as e:
                print(
                    f"Warning: Error en atención tardía, usando features sin atención: {e}"
                )
                x_final = x_late
        else:
            x_final = x_late

        # --- Generación de CAMs multi-escala con manejo robusto ---
        cam_late = self.cam_conv_late(x_final)  # [B, num_classes, H/8, W/8]

        # Fusionar CAMs de diferentes escalas con manejo de errores
        try:
            # Redimensionar cam_mid para que coincida con cam_late
            cam_mid_resized = F.interpolate(
                cam_mid, size=cam_late.shape[2:], mode="bilinear", align_corners=False
            )
        except RuntimeError as e:
            print(f"Warning: Error redimensionando CAM intermedio: {e}")
            cam_mid_resized = F.adaptive_avg_pool2d(cam_mid, cam_late.shape[2:])

        # Concatenar y fusionar CAMs
        cam_concat = torch.cat(
            [cam_mid_resized, cam_late], dim=1
        )  # [B, num_classes*2, H, W]
        cam_fused = self.cam_fusion(cam_concat)  # [B, num_classes, H, W]

        # --- Rama de clasificación principal con estabilidad numérica ---
        cls_x = self.avgpool(x_final)  # [B, 1664, 1, 1]
        cls_x = torch.flatten(cls_x, 1)  # [B, 1664]

        # Aplicar clamp para estabilidad numérica
        cls_x = torch.clamp(cls_x, min=-10.0, max=10.0)

        cls_logits = self.classifier(cls_x)  # [B, num_classes]

        # --- Rama de aprendizaje contrastivo con estabilidad numérica ---
        emb_x = self.avgpool(x_final)  # [B, 1664, 1, 1]
        emb_x = torch.flatten(emb_x, 1)  # [B, 1664]

        # Aplicar clamp para estabilidad numérica
        emb_x = torch.clamp(emb_x, min=-10.0, max=10.0)

        embeddings = self.projection_head(emb_x)  # [B, 256]

        # Normalizar embeddings para aprendizaje contrastivo
        embeddings = F.normalize(embeddings, p=2, dim=1)

        # Salida expandida: logits principales, logits auxiliares, embeddings, CAMs fusionados, mapas de atención
        return cls_logits, aux_logits, embeddings, cam_fused, attention_maps

    def get_model_info(self):
        """Retorna información del modelo para logging"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "model_name": "CAMCLWide",
            "backbone": "DenseNet169",
            "total_params": total_params,
            "trainable_params": trainable_params,
            "attention_points": 2,
            "has_cam": True,
            "has_contrastive": True,
            "has_aux_classifier": True,
            "embedding_dim": 256,
        }

    def set_training_mode(self, mode=True):
        """Controla el modo de entrenamiento con manejo específico de BatchNorm"""
        self.train(mode)

        # Mantener BatchNorm en eval para estabilidad si se especifica
        if not mode:  # En modo evaluación
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
