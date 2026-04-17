# src/training/loss_functions.py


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


def dice_loss(pred, target, smooth=1e-6):
    """
    Calcula la Dice Loss para alinear atención con anatomía.
    pred: [B, C, H, W] o [B, H, W] - Mapa de atención
    target: [B, 1, H, W] o [B, H, W] - Mapa anatómico
    NOTA: Se asume que target tiene 1 canal o la misma cantidad de canales que pred.
    Si pred tiene C>1 canales y target tiene 1 canal, se promedia pred por canales.
    """
    # Si pred tiene más de 1 canal y target tiene 1 canal, promediar pred
    if pred.dim() == target.dim() and pred.shape[1] > 1 and target.shape[1] == 1:
        # Promediar canales de pred -> [B, C, H, W] -> [B, 1, H, W]
        pred = torch.mean(pred, dim=1, keepdim=True)  # [B, 1, H, W]
    elif pred.dim() == target.dim() and pred.shape[1] == 1 and target.shape[1] == 1:
        # Ambos tienen 1 canal, está bien
        pass
    elif pred.dim() == target.dim() and pred.shape[1:] == target.shape[1:]:
        # Mismas dimensiones espaciales y número de canales
        pass
    elif (
        pred.dim() == target.dim() - 1 and pred.shape[1:] == target.shape[1:]
    ):  # pred [B, H, W], target [B, 1, H, W] o [B, C, H, W]
        # pred no tiene dim de canal, target sí. Expandir pred.
        pred = pred.unsqueeze(1)  # [B, 1, H, W]
    elif (
        target.dim() == pred.dim() - 1 and target.shape[1:] == pred.shape[1:]
    ):  # target [B, H, W], pred [B, 1, H, W] o [B, C, H, W]
        # target no tiene dim de canal, pred sí. Expandir target.
        target = target.unsqueeze(1)  # [B, 1, H, W]
    else:
        # Dimensiones no compatibles
        raise ValueError(
            f"Dimensiones incompatibles para Dice Loss: pred {pred.shape}, target {target.shape}"
        )

    # Asegurar que ambas tengan la misma forma
    if pred.shape != target.shape:
        # Intentar redimensionar target para que coincida con pred (si target tiene 1 canal)
        if (
            target.shape[1] == 1
            and pred.shape[0] == target.shape[0]
            and pred.shape[2:] == target.shape[2:]
        ):
            target = target.expand_as(
                pred
            )  # [B, 1, H, W] -> [B, C, H, W] o [B, 1, H, W] -> [B, 1, H, W]
        elif (
            pred.shape[1] == 1
            and pred.shape[0] == target.shape[0]
            and pred.shape[2:] == target.shape[2:]
        ):
            pred = pred.expand_as(
                target
            )  # [B, 1, H, W] -> [B, C, H, W] o [B, 1, H, W] -> [B, 1, H, W]
        else:
            raise ValueError(
                f"Dimensiones no se pueden hacer compatibles para Dice Loss: pred {pred.shape}, target {target.shape}"
            )

    # Ahora pred y target deben tener la misma forma
    # Clamp values para evitar valores extremos
    pred = torch.clamp(pred, 0.0, 1.0)
    target = torch.clamp(target, 0.0, 1.0)

    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)

    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()

    dice = (2.0 * intersection + smooth) / (union + smooth)
    loss = 1.0 - dice

    # Verificar si hay NaN/Inf en dice loss
    if torch.isnan(loss) or torch.isinf(loss):
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    return loss  # Devolvemos 1 - Dice para minimizar


class TotalLoss(nn.Module):
    """
    Combinación de pérdida de clasificación y pérdida de atención anatómica.
    L_total = L_cls + λ_att * L_att
    """

    def __init__(self, class_weights=None, lambda_attention=0.05, label_smoothing=0.1):
        super().__init__()
        self.lambda_attention = lambda_attention
        self.class_weights = class_weights
        self.cls_loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32)
            if class_weights is not None
            else None,
            label_smoothing=label_smoothing,
        )
        self.att_loss_fn = dice_loss

    def forward(self, y_pred, y_true, attention_maps=None, anatomical_priors=None):
        # Pérdida de clasificación con verificación de estabilidad
        L_cls = self.cls_loss_fn(y_pred, y_true)

        # Verificar si hay NaN/Inf en la pérdida de clasificación
        if torch.isnan(L_cls) or torch.isinf(L_cls):
            print("WARNING: NaN/Inf detected in classification loss")
            L_cls = torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)

        # Pérdida de atención (si se proporcionan los mapas y priors)
        L_att = torch.tensor(0.0, dtype=torch.float32, device=y_pred.device)
        if (
            attention_maps is not None
            and anatomical_priors is not None
            and len(attention_maps) > 0
        ):
            num_att_maps = 0
            for (
                att_map
            ) in attention_maps.values():  # Iterar solo sobre los mapas de atención
                # Redimensionar prior anatómico para que coincida con la resolución de este mapa de atención
                # anatomical_priors: [B, 1, H_prior, W_prior]
                # att_map: [B, C_att, H_att, W_att]
                resized_prior = F.interpolate(
                    anatomical_priors,  # Usar el tensor completo
                    size=att_map.shape[2:],  # Tomar H_att, W_att del mapa de atención
                    mode="bilinear",
                    align_corners=False,
                )
                # resized_prior ahora es [B, 1, H_att, W_att]
                # att_map es [B, C_att, H_att, W_att]
                # Dice Loss espera que ambas tengan la misma forma o maneje la diferencia de canales
                L_att += self.att_loss_fn(att_map, resized_prior)
                num_att_maps += 1
            if num_att_maps > 0:
                L_att = L_att / num_att_maps  # Promedio sobre los mapas de atención

        # Pérdida total
        L_total = L_cls + self.lambda_attention * L_att

        return L_total, L_cls, L_att
