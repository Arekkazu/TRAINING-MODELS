# scripts/export_marrnet.py

import torch
import hydra
from omegaconf import DictConfig
import os
from src.models.architectures.marrnet_medical import MARRNetMedical
from src.training.loss_functions import TotalLoss

def export_marrnet_from_checkpoint(checkpoint_path, output_model_path, num_classes=5, alpha=0.5, gamma=0.8):
    """
    Exporta un modelo MARRNetMedical entrenado desde un checkpoint de PyTorch Lightning

    Args:
        checkpoint_path (str): Ruta al checkpoint de PyTorch Lightning (.ckpt)
        output_model_path (str): Ruta donde se guardará el modelo exportado (.pth)
        num_classes (int): Número de clases para la clasificación
        alpha (float): Parámetro de atención anatómica
        gamma (float): Parámetro de atención anatómica
    """
    print(f"Cargando checkpoint desde: {checkpoint_path}")

    # Cargar el checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Inicializar el modelo
    model = MARRNetMedical(
        num_classes=num_classes,
        alpha=alpha,
        gamma=gamma
    )

    # Procesar el state_dict
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        # Remover prefijo 'model.' si existe
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("model."):
                new_key = key[6:]  # Remover 'model.'
            else:
                new_key = key
            new_state_dict[new_key] = value

        # Filtrar claves que no pertenecen al modelo
        expected_keys = model.state_dict().keys()
        filtered_state_dict = {k: v for k, v in new_state_dict.items() if k in expected_keys}

        # Cargar el estado filtrado
        model.load_state_dict(filtered_state_dict, strict=True)
    else:
        # Si el checkpoint es solo el state_dict del modelo
        model.load_state_dict(checkpoint, strict=True)

    # Poner en modo evaluación
    model.eval()

    # Crear directorio de salida si no existe
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)

    # Guardar el modelo
    print(f"Exportando modelo a: {output_model_path}")
    torch.save(model.state_dict(), output_model_path)
    print("✅ Modelo exportado exitosamente.")
    print(f"📊 Parámetros del modelo: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print("🔧 Configurando entorno para exportación de MARRNetMedical...")

    # Rutas y parámetros
    checkpoint_path = cfg.eval.checkpoint_path
    output_model_path = cfg.eval.output_model_path
    num_classes = cfg.dataset.num_classes
    alpha = cfg.model.attention_alpha
    gamma = cfg.model.attention_gamma

    # Verificar que las rutas estén definidas
    if not checkpoint_path or not output_model_path:
        raise ValueError("Por favor, proporcione las rutas del checkpoint y del modelo exportado")

    # Exportar el modelo
    export_marrnet_from_checkpoint(
        checkpoint_path=checkpoint_path,
        output_model_path=output_model_path,
        num_classes=num_classes,
        alpha=alpha,
        gamma=gamma
    )

if __name__ == "__main__":
    main()
