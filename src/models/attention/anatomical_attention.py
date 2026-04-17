# src/models/attention/anatomical_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnatomicalAttentionModule(nn.Module):
    """
    Módulo de atención anatómica plug-and-play basado en el diseño de la Fase 3
    Fórmula: A = γ × (α × Aₛ + (1-α) × A꜀) ⊙ P + (1-γ) × 1
    Implementación corregida para Mixed Precision.
    """

    def __init__(self, in_channels, reduction_ratio=16, alpha=0.5, gamma=0.8):
        super().__init__()
        # Usar nn.Parameter para alpha y gamma para manejo correcto en mixed precision
        self.alpha_param = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
        self.gamma_param = nn.Parameter(torch.tensor(gamma, dtype=torch.float32))

        # --- Atención Espacial (A_s) ---
        # Capa convolucional 1x1 para reducir canales - CRÍTICO: bias=True para mixed precision
        self.sa_conv1 = nn.Conv2d(
            in_channels,
            max(
                1, in_channels // reduction_ratio
            ),  # Mínimo 6 canales para compatibilidad checkpoint
            kernel_size=1,
            bias=True,  # ¡CRÍTICO para mixed precision!
        )
        self.sa_bn1 = nn.BatchNorm2d(max(1, in_channels // reduction_ratio))
        self.sa_relu = nn.ReLU(inplace=False)  # inplace=False más estable
        # DepthwiseConv3x3 como en el pseudocódigo de la Fase 3
        reduced_channels = max(1, in_channels // reduction_ratio)
        self.sa_dwconv = nn.Conv2d(
            reduced_channels,
            reduced_channels,
            kernel_size=3,
            padding=1,
            groups=reduced_channels,  # Depthwise
            bias=True,  # ¡CRÍTICO para mixed precision!
        )
        self.sa_bn2 = nn.BatchNorm2d(reduced_channels)
        self.sa_sigmoid = nn.Sigmoid()

        # --- Atención por Canal (A_c) ---
        self.ca_gap = nn.AdaptiveAvgPool2d(1)
        self.ca_fc1 = nn.Linear(
            in_channels,
            max(1, in_channels // reduction_ratio),
            bias=True,  # ¡CRÍTICO para mixed precision!
        )
        self.ca_relu_ca = nn.ReLU(inplace=False)  # inplace=False más estable
        self.ca_fc2 = nn.Linear(
            max(1, in_channels // reduction_ratio),
            in_channels,
            bias=True,  # ¡CRÍTICO para mixed precision!
        )
        self.ca_sigmoid = nn.Sigmoid()

        # Almacenar reduced_channels para uso en forward
        self.reduced_channels = reduced_channels

        # --- Capa residual ---
        self.residual_conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=1, bias=False
        )  # Usualmente sin bias en residual

    def forward(self, features, anatomical_prior=None):
        # features: [B, C, H, W]
        # anatomical_prior: [B, 1, H_prior, W_prior] o None
        B, C, H, W = features.shape

        # --- 1. Atención Espacial (A_s) ---
        sa_x = self.sa_conv1(features)  # [B, C, H, W] -> [B, C//r, H, W]
        sa_x = self.sa_bn1(sa_x)
        sa_x = self.sa_relu(sa_x)
        sa_x = self.sa_dwconv(sa_x)  # [B, C//r, H, W] -> [B, C//r, H, W]
        sa_x = self.sa_bn2(sa_x)
        sa_x_sigmoid = self.sa_sigmoid(sa_x)  # [B, C//r, H, W]
        # Promediar canales para obtener atención espacial [B, 1, H, W]
        # Usar reducción más estable para mixed precision
        spatial_att = torch.mean(sa_x_sigmoid, dim=1, keepdim=True)  # [B, 1, H, W]
        spatial_att = torch.clamp(
            spatial_att, min=1e-8, max=1.0
        )  # Estabilidad numérica

        # --- 2. Atención por Canal (A_c) ---
        ca_x = self.ca_gap(features)  # [B, C, H, W] -> [B, C, 1, 1]
        ca_x = torch.flatten(ca_x, 1)  # [B, C, 1, 1] -> [B, C]
        ca_x = self.ca_fc1(ca_x)  # [B, C] -> [B, C//r]
        ca_x = self.ca_relu_ca(ca_x)  # [B, C//r]
        ca_x = self.ca_fc2(ca_x)  # [B, C//r] -> [B, C]
        channel_att = self.ca_sigmoid(ca_x).view(B, C, 1, 1)  # [B, C, 1, 1]

        # --- 3. Fusión espacial-canal ---
        # Interpolar A_c para que tenga las mismas dimensiones espaciales que A_s
        # A_c es [B, C, 1, 1], A_s es [B, 1, H, W]
        # Queremos interpolar A_c a [B, C, H, W]
        channel_att_interp = F.interpolate(
            channel_att,
            size=(H, W),  # [H, W] del tensor features original
            mode="bilinear",
            align_corners=False,
        )  # [B, C, H, W]

        # Calcular combinación intermedia: α * A_s + (1-α) * A_c_interp
        # A_s: [B, 1, H, W], A_c_interp: [B, C, H, W]
        # PyTorch hará broadcast de A_s a [B, C, H, W] al sumar con A_c_interp
        combined_att_intermediate = (
            self.alpha_param * spatial_att
            + (1.0 - self.alpha_param) * channel_att_interp
        )  # [B, C, H, W]

        # --- 4. Aplicar priorización anatómica ---
        if anatomical_prior is not None:
            # Redimensionar prior anatómico para que coincida con las dimensiones espaciales de features
            # anatomical_prior: [B, 1, H_prior, W_prior]
            resized_prior = F.interpolate(
                anatomical_prior,
                size=features.shape[2:],  # [H, W] del tensor features original
                mode="bilinear",
                align_corners=False,
            )  # [B, 1, H, W]
            # Aplicar prior: A = γ * (combined_intermediate * P) + (1-γ) * 1
            # combined_intermediate: [B, C, H, W]
            # P (resized): [B, 1, H, W] -> broadcast a [B, C, H, W] al multiplicar
            attention_map = self.gamma_param * (
                combined_att_intermediate * resized_prior
            ) + (1.0 - self.gamma_param) * torch.ones_like(
                combined_att_intermediate,
                dtype=combined_att_intermediate.dtype,
                device=combined_att_intermediate.device,
            )
        else:
            # Sin prior: A = combined_intermediate
            attention_map = combined_att_intermediate

        # --- 5. Aplicación residual ---
        # attended_features = features * attention_map
        attended_features = features * attention_map  # [B, C, H, W] * [B, C, H, W]
        # out = self.residual_conv(attended_features) + features
        out = (
            self.residual_conv(attended_features) + features
        )  # [B, C, H, W] + [B, C, H, W]

        return out, attention_map
