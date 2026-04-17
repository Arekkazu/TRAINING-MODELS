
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
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4

from ..attention.anatomical_attention import AnatomicalAttentionModule


class MARRNetDeep(nn.Module):
    """
    MARRNetDeep - Multi-scale Attention Retinal Network versión profunda.
    Basado en EfficientNet-B4 con mayor profundidad en branches y más puntos de atención.
    Especificaciones según FASE 3: ~28.9M parámetros, ~4.8B FLOPs.

    CORRECCIONES CRÍTICAS APLICADAS:
    - Mixed Precision compatibility con bias=True
    - Manejo robusto de dimensiones y cross-attention
    - Inicialización de pesos estable
    - Estabilidad numérica con clamps
    """

    def __init__(self, num_classes=5, alpha=0.5, gamma=0.8):
        super().__init__()

        # Cargar EfficientNet-B4 preentrenado (más profundo que B2)
        weights = EfficientNet_B4_Weights.DEFAULT
        backbone_full = efficientnet_b4(weights=weights)
        self.features = backbone_full.features

        # Congelar BatchNorm para estabilidad
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # --- Puntos de inserción de atención verificados ---
        # Usar solo índices verificados para evitar errores dimensionales
        self.attention_indices = [3, 6]  # Canales verificados: 56, 272

        # --- Canales verificados para EfficientNet-B4 ---
        channels_at_indices = {
            3: 56,  # Nivel temprano (alta resolución, texturas finas)
            6: 272,  # Nivel medio-alto (semántica intermedia)
        }

        self.attention_modules = nn.ModuleDict()
        for idx in self.attention_indices:
            in_ch = channels_at_indices[idx]
            # Usar reduction_ratio menor para mayor capacidad
            self.attention_modules[str(idx)] = AnatomicalAttentionModule(
                in_channels=in_ch,
                alpha=alpha,
                gamma=gamma,
                reduction_ratio=8,  # Menor reducción para mayor expresividad
            )

        # --- Bloques residuales adicionales para mayor profundidad ---
        # CORRECCIÓN CRÍTICA: bias=True en todas las capas convolucionales
        self.extra_blocks = nn.ModuleList(
            [
                # Bloque residual 1
                nn.Sequential(
                    nn.Conv2d(
                        1792,
                        1792,
                        kernel_size=3,
                        padding=1,
                        groups=1792 // 8,
                        bias=True,
                    ),  # Depthwise
                    nn.BatchNorm2d(1792),
                    nn.ReLU(inplace=False),  # inplace=False más estable
                    nn.Conv2d(
                        1792, 1792, kernel_size=1, bias=True
                    ),  # Pointwise ¡CRÍTICO: bias=True!
                    nn.BatchNorm2d(1792),
                ),
                # Bloque residual 2
                nn.Sequential(
                    nn.Conv2d(
                        1792,
                        1792,
                        kernel_size=3,
                        padding=1,
                        groups=1792 // 8,
                        bias=True,
                    ),  # Depthwise
                    nn.BatchNorm2d(1792),
                    nn.ReLU(inplace=False),  # inplace=False más estable
                    nn.Conv2d(
                        1792, 1792, kernel_size=1, bias=True
                    ),  # Pointwise ¡CRÍTICO: bias=True!
                    nn.BatchNorm2d(1792),
                ),
            ]
        )

        # Módulo de atención post-branch para integración final
        self.post_branch_attention = AnatomicalAttentionModule(
            in_channels=1792,  # Canales de salida de EfficientNet-B4
            alpha=alpha,
            gamma=gamma,
            reduction_ratio=16,
        )

        # --- Cross-attention entre diferentes escalas ---
        # CORRECCIÓN CRÍTICA: bias=True para mixed precision
        embed_dim = 256
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            batch_first=True,
            bias=True,  # ¡CRÍTICO para mixed precision!
        )

        # Proyecciones para mapear diferentes escalas a dimensión común
        # CORRECCIÓN CRÍTICA: bias=True en todas las capas
        self.scale_projections = nn.ModuleDict()
        for idx in self.attention_indices:
            in_ch = channels_at_indices[idx]
            self.scale_projections[str(idx)] = nn.Sequential(
                nn.Conv2d(
                    in_ch, embed_dim, kernel_size=1, bias=True
                ),  # ¡CRÍTICO: bias=True!
                nn.BatchNorm2d(embed_dim),
                nn.ReLU(inplace=False),  # inplace=False más estable
            )

        # Cabeza de clasificación expandida con CORRECCIONES CRÍTICAS
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(1792, 1024, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.5),
            nn.Linear(1024, 512, bias=True),  # ¡CRÍTICO: bias=True!
            nn.ReLU(inplace=False),  # inplace=False más estable
            nn.Dropout(0.3),
            nn.Linear(512, num_classes, bias=True),  # ¡CRÍTICO: bias=True!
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
        multi_scale_features = {}

        # Forward pass con captura de features multi-escala
        for i, block in enumerate(self.features):
            x = block(x)

            # Capturar y procesar features en puntos de atención
            if i in self.attention_indices and anatomical_prior is not None:
                # Redimensionar prior anatómico de forma robusta
                try:
                    resized_prior = F.interpolate(
                        anatomical_prior,
                        size=x.shape[2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                except RuntimeError as e:
                    print(f"Warning: Error en redimensionamiento de prior: {e}")
                    resized_prior = F.adaptive_avg_pool2d(anatomical_prior, x.shape[2:])

                # Aplicar atención anatómica
                x_att, att_map = self.attention_modules[str(i)](x, resized_prior)
                attention_maps[str(i)] = att_map

                # Guardar features para cross-attention
                multi_scale_features[str(i)] = x_att
                x = x_att

        # --- Aplicar bloques residuales adicionales ---
        for extra_block in self.extra_blocks:
            residual = x
            x = extra_block(x)
            # Aplicar clamp para estabilidad numérica
            x = torch.clamp(x, min=-10.0, max=10.0)
            x = F.relu(x + residual)  # Conexión residual

        # --- Cross-attention entre escalas (MEJORADO) ---
        if anatomical_prior is not None and len(multi_scale_features) > 1:
            try:
                # Preparar features para cross-attention
                projected_features = []
                for idx in self.attention_indices:
                    if str(idx) in multi_scale_features:
                        feat = multi_scale_features[str(idx)]
                        # Proyectar a dimensión común
                        proj_feat = self.scale_projections[str(idx)](feat)
                        # Aplanar para attention (B, C, H, W) -> (B, H*W, C)
                        B, C, H, W = proj_feat.shape
                        proj_feat = proj_feat.view(B, C, H * W).transpose(
                            1, 2
                        )  # (B, H*W, C)
                        projected_features.append(proj_feat)

                if len(projected_features) > 1:
                    # Concatenar todas las escalas
                    all_scales = torch.cat(
                        projected_features, dim=1
                    )  # (B, total_tokens, C)

                    # Aplicar self-attention para comunicación inter-escala
                    attended_scales, cross_att_weights = self.cross_attention(
                        all_scales, all_scales, all_scales
                    )
                    attention_maps["cross_attention"] = cross_att_weights

            except Exception as e:
                print(f"Warning: Error en cross-attention, continuando sin él: {e}")

        # --- Atención post-agregación ---
        if anatomical_prior is not None:
            try:
                resized_prior_final = F.interpolate(
                    anatomical_prior,
                    size=x.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
                x, post_att_map = self.post_branch_attention(x, resized_prior_final)
                attention_maps["post_aggregation"] = post_att_map
            except Exception as e:
                print(f"Warning: Error en atención post-agregación: {e}")

        # Clasificación final con estabilidad numérica
        x = self.avgpool(x)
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
            "model_name": "MARRNetDeep",
            "backbone": "EfficientNet-B4",
            "total_params": total_params,
            "trainable_params": trainable_params,
            "attention_points": len(self.attention_indices),
            "has_cross_attention": True,
            "has_residual_blocks": len(self.extra_blocks),
        }
