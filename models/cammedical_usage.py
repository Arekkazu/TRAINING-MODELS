#!/usr/bin/env python3
"""
Código de ejemplo para usar el modelo CAMMedical convertido
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configurar cache offline
cache_dir = Path(__file__).parent.parent / "pretrained_models_cache"
cache_dir.mkdir(exist_ok=True)
os.environ["TORCH_HOME"] = str(cache_dir)
os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)

import torch

from src.models.architectures.camcl_medical import CAMCLMedical


def load_model(model_path=None):
    """Cargar modelo CAMMedical entrenado"""

    print("🏥 Cargando modelo CAMMedical...")

    # Definir ruta por defecto si no se proporciona
    if model_path is None:
        model_path = Path(__file__).parent / "cammedical_converted.pth"

    # Crear modelo
    model = CAMCLMedical(num_classes=5, alpha=0.5, gamma=0.8)

    # Cargar pesos entrenados
    model.load_state_dict(torch.load(model_path, map_location="cpu"))

    # Modo evaluación
    model.eval()

    print("   ✅ Modelo cargado exitosamente")
    return model


def predict(model, image, anatomical_prior=None):
    """
    Realizar predicción con el modelo CAMMedical

    Args:
        model: Modelo CAMMedical cargado
        image: Tensor [1, 3, H, W] o [3, H, W] - imagen médica
        anatomical_prior: Tensor [1, 1, H, W] o [1, H, W] - prior anatómico (opcional)

    Returns:
        dict con predicción y mapas de atención
    """

    with torch.no_grad():
        # Asegurar dimensiones correctas
        if image.dim() == 3:  # [3, H, W] -> [1, 3, H, W]
            image = image.unsqueeze(0)

        if anatomical_prior is None:
            # Crear prior dummy si no se proporciona
            anatomical_prior = torch.ones(1, 1, image.shape[2], image.shape[3])
        elif anatomical_prior.dim() == 2:  # [H, W] -> [1, 1, H, W]
            anatomical_prior = anatomical_prior.unsqueeze(0).unsqueeze(0)
        elif anatomical_prior.dim() == 3:  # [1, H, W] -> [1, 1, H, W]
            anatomical_prior = anatomical_prior.unsqueeze(0)

        # Inferencia CAMMedical
        logits, embeddings, cam_features, attention_maps = model(
            image, anatomical_prior
        )

        # Procesar resultados
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1)
        confidence = torch.max(probabilities, dim=1)[0]

        return {
            "predicted_class": predicted_class.item(),
            "confidence": confidence.item(),
            "probabilities": probabilities[0].cpu().numpy(),
            "logits": logits[0].cpu().numpy(),
            "embeddings": embeddings[0].cpu().numpy(),
            "cam_features": cam_features[0].cpu().numpy(),
            "attention_maps": {k: v.cpu().numpy() for k, v in attention_maps.items()},
        }


def example_usage():
    """Ejemplo de uso del modelo"""

    print("=" * 60)
    print("🏥 EJEMPLO DE USO - CAMMedical")
    print("=" * 60)

    # Cargar modelo
    model = load_model()

    # Información del modelo
    print("\n📊 Información del modelo:")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   • Parámetros totales: {total_params:,}")
    print(f"   • Clases: 5 (Grado 0-4 Retinopatía Diabética)")
    print(f"   • Arquitectura: CAMMedical (CAMCL Medical)")

    # Crear datos de ejemplo
    print("\n🧪 Realizando predicción de ejemplo...")
    example_image = torch.randn(1, 3, 1024, 708)  # Imagen de ejemplo
    example_prior = torch.randn(1, 1, 1024, 708)  # Prior anatómico de ejemplo

    # Predicción
    result = predict(model, example_image, example_prior)

    print(f"\n📋 Resultados:")
    print(f"   • Clase predicha: {result['predicted_class']}")
    print(f"   • Confianza: {result['confidence']:.4f}")
    print(f"   • Probabilidades por clase:")
    for i, prob in enumerate(result["probabilities"]):
        print(f"      - Clase {i}: {prob:.4f}")
    print(f"   • Shape de embeddings: {result['embeddings'].shape}")
    print(f"   • Shape de CAM features: {result['cam_features'].shape}")
    print(f"   • Mapas de atención: {list(result['attention_maps'].keys())}")

    print("\n✅ Ejemplo completado exitosamente!")
    print("=" * 60)


if __name__ == "__main__":
    example_usage()
