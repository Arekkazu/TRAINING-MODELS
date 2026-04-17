# src/evaluation/visualization.py

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import os


def visualize_attention_maps(
    image, attention_maps, anatomical_prior=None, save_path=None
):
    """
    Visualiza los mapas de atención junto con la imagen original y el mapa anatómico.
    image: Tensor [C, H, W] o PIL Image
    attention_maps: Dict de {nombre_punto: tensor_mapa_atención}
    anatomical_prior: Tensor [1, H, W] o None
    save_path: Ruta para guardar la figura
    """
    # Convertir imagen a numpy si es tensor
    if isinstance(image, torch.Tensor):
        image = transforms.ToPILImage()(image)

    fig, axes = plt.subplots(1, len(attention_maps) + 2, figsize=(15, 5))
    fig.suptitle("Visualización de Mapas de Atención")

    # Mostrar imagen original
    axes[0].imshow(image)
    axes[0].set_title("Imagen Original")
    axes[0].axis("off")

    # Mostrar mapa anatómico si está disponible
    if anatomical_prior is not None:
        axes[1].imshow(
            anatomical_prior.squeeze().numpy(), cmap="hot", interpolation="nearest"
        )
        axes[1].set_title("Mapa Anatómico")
        axes[1].axis("off")
        start_idx = 2
    else:
        start_idx = 1

    # Mostrar mapas de atención
    for i, (name, att_map) in enumerate(attention_maps.items()):
        ax = axes[start_idx + i]
        ax.imshow(
            att_map.squeeze().detach().cpu().numpy(),
            cmap="hot",
            interpolation="nearest",
        )
        ax.set_title(f"Atención - {name}")
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_metrics_comparison(experiment_results, metric_name="accuracy"):
    """
    Grafica la comparación de una métrica entre diferentes experimentos.
    experiment_results: Lista de diccionarios con resultados
    metric_name: Nombre de la métrica a graficar
    """
    labels = [res["experiment_id"] for res in experiment_results]
    values = [res[metric_name] for res in experiment_results]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(labels)), values, tick_label=labels)
    plt.title(f"Comparación de {metric_name}")
    plt.ylabel(metric_name)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Añadir valores encima de las barras
    for bar, value in zip(bars, values):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    plt.show()


def create_attention_anatomy_overlay(image, attention_map, anatomical_prior, alpha=0.5):
    """
    Crea una superposición del mapa de atención sobre la imagen original, con el mapa anatómico como referencia.
    """
    # Convertir a numpy
    if isinstance(image, torch.Tensor):
        image = transforms.ToPILImage()(image)
    image_np = np.array(image)

    # Normalizar mapas
    att_np = attention_map.squeeze().detach().cpu().numpy()
    att_np = (att_np - att_np.min()) / (att_np.max() - att_np.min())

    if anatomical_prior is not None:
        prior_np = anatomical_prior.squeeze().numpy()
        prior_np = (prior_np - prior_np.min()) / (prior_np.max() - prior_np.min())

    # Crear overlay
    overlay = image_np.copy()
    # Aplicar mapa de atención como heatmap sobre la imagen
    heatmap = plt.cm.jet(att_np)[..., :3]  # Convertir a RGB
    heatmap = (heatmap * 255).astype(np.uint8)
    overlay = cv2.addWeighted(overlay, 1 - alpha, heatmap, alpha, 0)

    if anatomical_prior is not None:
        # Superponer contornos del mapa anatómico
        contours, _ = cv2.findContours(
            (prior_np * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)  # Contorno azul

    return overlay
