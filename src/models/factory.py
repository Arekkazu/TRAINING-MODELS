# src/models/factory.py

import warnings
from typing import Any, Dict, List, Optional

import torch

from .architectures.agcnn_lite import AGCNNLite
from .architectures.agcnn_medical import AGCNNMedical
from .architectures.camcl_medical import CAMCLMedical
from .architectures.camcl_wide import CAMCLWide
from .architectures.csanet_large import CSANetLarge
from .architectures.csanet_medical import CSANetMedical
from .architectures.csanet_small import CSANetSmall
from .architectures.drfnet_baseline import DRFNetBaseline
from .architectures.marrnet_deep import MARRNetDeep
from .architectures.marrnet_medical import MARRNetMedical

# REGISTRO COMPLETO DE MODELOS FASE 3
MODEL_REGISTRY = {
    # CSANet Family (Convolutional Self-Attention Network)
    "CSANetMedical": CSANetMedical,  # EfficientNet-B3, ~12.3M params
    "CSANetSmall": CSANetSmall,  # EfficientNet-B0, ~5.1M params
    "CSANetLarge": CSANetLarge,  # EfficientNet-B5, ~30.2M params
    # AG-CNN Family (Attention-Guided CNN)
    "AGCNNMedical": AGCNNMedical,  # ResNet-50, ~25.8M params
    "AGCNNLite": AGCNNLite,  # ResNet-34, ~12.5M params
    # MARRNet Family (Multi-scale Attention Retinal Network)
    "MARRNetMedical": MARRNetMedical,  # EfficientNet-B2, ~18.4M params
    "MARRNetDeep": MARRNetDeep,  # EfficientNet-B4, ~28.9M params
    # CAMCL Family (Class Activation Map + Contrastive Learning)
    "CAMCLMedical": CAMCLMedical,  # DenseNet-121, ~8.2M params
    "CAMCLWide": CAMCLWide,  # DenseNet-169, ~15.7M params
    # Baseline
    "DRFNetBaseline": DRFNetBaseline,  # ResNet-34, ~6.8M params
}

# ESPECIFICACIONES TÉCNICAS SEGÚN FASE 3
MODEL_SPECS = {
    "CSANetMedical": {
        "backbone": "EfficientNet-B3",
        "target_params": "~12.3M",
        "target_flops": "~1.8B",
        "attention_points": 1,
        "input_size": (1024, 708),
        "description": "Balance óptimo general",
    },
    "CSANetSmall": {
        "backbone": "EfficientNet-B0",
        "target_params": "~5.1M",
        "target_flops": "~0.9B",
        "attention_points": 3,
        "input_size": (1024, 708),
        "description": "Versión ligera para validación concepto",
    },
    "CSANetLarge": {
        "backbone": "EfficientNet-B5",
        "target_params": "~30.2M",
        "target_flops": "~3.5B",
        "attention_points": 1,
        "input_size": (1024, 708),
        "description": "Capacidad máxima para comparación",
    },
    "AGCNNMedical": {
        "backbone": "ResNet-50",
        "target_params": "~25.8M",
        "target_flops": "~4.2B",
        "attention_points": 3,
        "input_size": (1024, 708),
        "description": "Guía de atención multi-escala con pyramid",
    },
    "AGCNNLite": {
        "backbone": "ResNet-34",
        "target_params": "~12.5M",
        "target_flops": "~2.1B",
        "attention_points": 2,
        "input_size": (1024, 708),
        "description": "Reducción complejidad manteniendo multi-escala",
    },
    "MARRNetMedical": {
        "backbone": "EfficientNet-B2",
        "target_params": "~18.4M",
        "target_flops": "~3.1B",
        "attention_points": 3,
        "input_size": (1024, 708),
        "description": "Procesamiento paralelo multi-resolución",
    },
    "MARRNetDeep": {
        "backbone": "EfficientNet-B4",
        "target_params": "~28.9M",
        "target_flops": "~4.8B",
        "attention_points": 4,
        "input_size": (1024, 708),
        "description": "Mayor profundidad en branches",
    },
    "CAMCLMedical": {
        "backbone": "DenseNet-121",
        "target_params": "~8.2M",
        "target_flops": "~2.3B",
        "attention_points": 1,
        "input_size": (1024, 708),
        "description": "Explicabilidad integrada + aprendizaje contrastivo",
    },
    "CAMCLWide": {
        "backbone": "DenseNet-169",
        "target_params": "~15.7M",
        "target_flops": "~3.9B",
        "attention_points": 2,
        "input_size": (1024, 708),
        "description": "Mayor capacidad representacional",
    },
    "DRFNetBaseline": {
        "backbone": "ResNet-34",
        "target_params": "~6.8M",
        "target_flops": "~1.2B",
        "attention_points": 0,
        "input_size": (1024, 708),
        "description": "Punto comparación simple sin atención",
    },
}


def get_model(model_name: str, **kwargs) -> torch.nn.Module:
    """
    Fábrica mejorada para instanciar modelos con validación.

    Args:
        model_name: Nombre del modelo del registro
        **kwargs: Argumentos para el constructor del modelo

    Returns:
        torch.nn.Module: Instancia del modelo

    Raises:
        ValueError: Si el modelo no existe
        RuntimeError: Si hay error en la inicialización
    """
    if model_name not in MODEL_REGISTRY:
        available_models = list(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Modelo desconocido: {model_name}. Modelos disponibles: {available_models}"
        )

    model_class = MODEL_REGISTRY[model_name]

    try:
        # Configuración por defecto
        default_config = {"num_classes": 5}

        # Solo agregar parámetros de atención para modelos que los soporten
        if not model_name.endswith("Baseline"):
            default_config.update({"alpha": 0.5, "gamma": 0.8})

        # Actualizar con kwargs del usuario
        default_config.update(kwargs)

        # Instanciar modelo
        model = model_class(**default_config)

        # Validar que el modelo se creó correctamente
        if not isinstance(model, torch.nn.Module):
            raise RuntimeError(f"El modelo {model_name} no es un nn.Module válido")

        return model

    except Exception as e:
        raise RuntimeError(f"Error creando modelo {model_name}: {str(e)}") from e


def validate_model(
    model: torch.nn.Module, model_name: str, input_size: tuple = (1, 3, 1024, 708)
) -> Dict[str, Any]:
    """
    Valida que un modelo funcione correctamente.

    Args:
        model: Instancia del modelo
        model_name: Nombre del modelo para referencia
        input_size: Tamaño de entrada para prueba

    Returns:
        dict: Resultados de validación
    """
    results = {
        "model_name": model_name,
        "valid": False,
        "error": None,
        "parameters": 0,
        "output_shape": None,
        "supports_anatomical_prior": False,
    }

    try:
        model.eval()

        # Contar parámetros
        total_params = sum(p.numel() for p in model.parameters())
        results["parameters"] = total_params

        # Crear entrada de prueba
        dummy_input = torch.randn(input_size)

        # Probar forward sin prior anatómico
        with torch.no_grad():
            output = model(dummy_input)

            # Manejar diferentes tipos de salida
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output

            results["output_shape"] = logits.shape

        # Probar forward con prior anatómico
        try:
            anatomical_prior = torch.randn(1, 1, input_size[2], input_size[3])
            with torch.no_grad():
                output_with_prior = model(dummy_input, anatomical_prior)
                results["supports_anatomical_prior"] = True
        except:
            results["supports_anatomical_prior"] = False

        results["valid"] = True

    except Exception as e:
        results["error"] = str(e)

    return results


def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    Obtiene información técnica de un modelo.

    Args:
        model_name: Nombre del modelo

    Returns:
        dict: Información técnica del modelo
    """
    if model_name not in MODEL_SPECS:
        raise ValueError(f"No hay especificaciones para el modelo: {model_name}")

    return MODEL_SPECS[model_name].copy()


def list_models(category: Optional[str] = None) -> List[str]:
    """
    Lista modelos disponibles, opcionalmente por categoría.

    Args:
        category: Categoría de modelos ('csanet', 'agcnn', 'marrnet', 'camcl', 'baseline')

    Returns:
        list: Lista de nombres de modelos
    """
    if category is None:
        return list(MODEL_REGISTRY.keys())

    category = category.lower()

    if category == "csanet":
        return [k for k in MODEL_REGISTRY.keys() if k.startswith("CSANet")]
    elif category == "agcnn":
        return [k for k in MODEL_REGISTRY.keys() if k.startswith("AGCNN")]
    elif category == "marrnet":
        return [k for k in MODEL_REGISTRY.keys() if k.startswith("MARRNet")]
    elif category == "camcl":
        return [k for k in MODEL_REGISTRY.keys() if k.startswith("CAMCL")]
    elif category == "baseline":
        return [k for k in MODEL_REGISTRY.keys() if "Baseline" in k]
    else:
        warnings.warn(f"Categoría desconocida: {category}")
        return list(MODEL_REGISTRY.keys())


def get_recommended_config(model_name: str) -> Dict[str, Any]:
    """
    Obtiene configuración recomendada para entrenar un modelo.

    Args:
        model_name: Nombre del modelo

    Returns:
        dict: Configuración recomendada
    """
    base_config = {
        "lr": 1e-4,
        "batch_size": 16,
        "epochs": 100,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealing",
        "weight_decay": 1e-4,
        "lambda_attention": 0.1,
    }

    # Ajustes específicos por modelo
    model_adjustments = {
        "CSANetSmall": {"batch_size": 32, "lr": 2e-4},
        "CSANetLarge": {"batch_size": 8, "lr": 5e-5},
        "AGCNNMedical": {"batch_size": 12, "lr": 8e-5},
        "MARRNetDeep": {"batch_size": 8, "lr": 5e-5},
        "CAMCLWide": {"batch_size": 12, "lr": 8e-5},
    }

    if model_name in model_adjustments:
        base_config.update(model_adjustments[model_name])

    return base_config
