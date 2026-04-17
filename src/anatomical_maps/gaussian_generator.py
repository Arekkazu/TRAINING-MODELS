import torch
import numpy as np
from .prior_fusion import (
    normalize_map,
    generate_vascular_pattern,
    combine_anatomical_priors,
)


def create_gaussian_map(height, width, center_x, center_y, sigma):
    """
    Crea un mapa gaussiano 2D.
    """
    x = np.arange(0, width, dtype=np.float32)
    y = np.arange(0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    exponent = -((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2 * sigma**2)
    gaussian_map = np.exp(exponent)

    return torch.tensor(gaussian_map, dtype=torch.float32)


def generate_anatomical_prior_map(
    height=1024, width=708, device="cpu", center_macula=None, center_disk=None
):
    """
    Genera un mapa de priorización anatómica basado en la Fase 3.
    Incorpora mácula, disco óptico y patrón vascular.
    """
    # Coordenadas estimadas si no se proporcionan
    if center_macula is None:
        center_macula = (width // 2, height // 2)  # Centro de la imagen
    if center_disk is None:
        center_disk = (int(width * 0.75), height // 2)  # Desplazado a la derecha

    # Mácula
    P_macula = create_gaussian_map(
        height, width, center_macula[0], center_macula[1], sigma=80
    )

    # Disco óptico
    P_disk = create_gaussian_map(
        height, width, center_disk[0], center_disk[1], sigma=60
    )

    # Vasos (simplificado como un patrón radial desde el disco óptico)
    P_vessels = generate_vascular_pattern(
        height, width, center_disk[0], center_disk[1], num_branches=8
    )
    # Opcional: Combinar con un mapa gaussiano para darle forma central al patrón
    # P_vessels = P_vessels * create_gaussian_map(height, width, center_disk[0], center_disk[1], sigma=200)

    # Combinación final
    P_combined = combine_anatomical_priors(P_macula, P_disk, P_vessels)

    # Convertir a tensor y asegurar dimensiones [B=1, C=1, H, W]
    P_tensor = P_combined.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    P_tensor = P_tensor.to(device)

    return P_tensor
