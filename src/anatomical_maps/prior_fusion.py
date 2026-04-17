import torch
import torch.nn.functional as F
import numpy as np


def normalize_map(map_tensor):
    """Normaliza un mapa al rango [0, 1]."""
    min_val = map_tensor.min()
    max_val = map_tensor.max()
    if max_val - min_val != 0:
        return (map_tensor - min_val) / (max_val - min_val)
    else:
        # Si todos los valores son iguales, devolver ceros
        return torch.zeros_like(map_tensor)


def generate_vascular_pattern(height, width, center_x, center_y, num_branches=6):
    """
    Genera un patrón vascular simplificado como radios desde un punto central.
    """
    x = np.arange(0, width, dtype=np.float32)
    y = np.arange(0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    # Calcular ángulo desde el centro
    angles = np.arctan2(yy - center_y, xx - center_x)

    # Calcular distancia desde el centro
    distances = np.sqrt((xx - center_y) ** 2 + (yy - center_x) ** 2)

    # Generar patrones radiales (simulando ramificaciones)
    # Sumar componentes sinusoidales para crear ramificaciones
    vascular_map = np.zeros_like(xx)
    for i in range(num_branches):
        angle_offset = (2 * np.pi * i) / num_branches
        # Diferencia angular desde la rama específica
        angle_diff = np.abs(angles - angle_offset)
        # Asegurar que la diferencia esté en [-pi, pi]
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
        # Hacer que sea más probable cerca de la rama (función gaussiana sobre la diferencia angular)
        angular_component = np.exp(-((angle_diff) ** 2) / (0.1**2))  # Ancho de la rama
        # Aumentar la intensidad cerca del centro y disminuir con la distancia
        radial_component = np.exp(
            -((distances) ** 2) / (2 * (height / 2) ** 2)
        )  # Dispersión
        vascular_map += angular_component * radial_component

    # Añadir componentes gaussianas en puntos de bifurcación (simplificado)
    # Supongamos puntos de bifurcación a lo largo de las ramas
    # Por simplicidad, no se implementan bifurcaciones reales aquí, pero se podría extender

    # Normalizar
    vascular_map = normalize_map(torch.tensor(vascular_map, dtype=torch.float32))
    return vascular_map


def combine_anatomical_priors(macula_map, disk_map, vascular_map):
    """
    Combina los mapas anatómicos según la fórmula de la Fase 3.
    P = normalizar(P_mácula + 0.8*P_disco + 0.6*P_vasos)
    """
    combined = macula_map + 0.8 * disk_map + 0.6 * vascular_map
    return normalize_map(combined)
