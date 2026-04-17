#!/usr/bin/env python3
"""
Launcher para entrenamientos offline con configuración automática
"""

import os
import sys
import subprocess
from pathlib import Path


def setup_offline_environment():
    """Configurar entorno offline"""
    cache_dir = Path(__file__).parent / "pretrained_models_cache"

    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print(f"🔒 Entorno offline configurado: {cache_dir}")


def run_training(model_name, **kwargs):
    """Ejecutar entrenamiento con modelo específico"""
    setup_offline_environment()

    # Construir comando
    cmd = ["python", "scripts/train_model.py"]

    # Agregar parámetros
    if model_name:
        cmd.extend(["model.name=" + model_name])

    for key, value in kwargs.items():
        cmd.append(f"{key}={value}")

    print(f"🚀 Ejecutando: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en entrenamiento: {e}")
        return False


def main():
    """Función principal"""
    import argparse

    parser = argparse.ArgumentParser(description="Launcher de entrenamiento offline")
    parser.add_argument("--model", type=str, default="AGCNNMedical",
                       help="Modelo a entrenar")
    parser.add_argument("--batch-size", type=int, default=12,
                       help="Tamaño de batch")
    parser.add_argument("--epochs", type=int, default=150,
                       help="Número de épocas")
    parser.add_argument("--lr", type=float, default=8e-5,
                       help="Learning rate")

    args = parser.parse_args()

    # Verificar cache
    cache_dir = Path(__file__).parent / "pretrained_models_cache"
    if not cache_dir.exists() or not list(cache_dir.rglob("*.pth")):
        print("❌ Cache de modelos no encontrado")
        print("💡 Ejecuta primero: python download_pretrained_models.py")
        sys.exit(1)

    # Ejecutar entrenamiento
    success = run_training(
        args.model,
        **{
            "training.batch_size": args.batch_size,
            "training.num_epochs": args.epochs,
            "training.learning_rate": args.lr,
            "experiment_suffix": f"{args.model.lower()}_offline"
        }
    )

    if success:
        print("🎉 Entrenamiento completado exitosamente")
    else:
        print("❌ Entrenamiento falló")
        sys.exit(1)


if __name__ == "__main__":
    main()
