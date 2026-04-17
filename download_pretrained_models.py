#!/usr/bin/env python3
"""
Script para descargar todos los modelos preentrenados necesarios para entrenar offline.
Este script descarga y guarda localmente todos los backbones requeridos por los modelos.
"""

import os
import sys
from pathlib import Path

import torch
import torchvision
from torchvision.models import (
    DenseNet121_Weights,
    DenseNet169_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_B2_Weights,
    EfficientNet_B3_Weights,
    EfficientNet_B4_Weights,
    EfficientNet_B5_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    # DenseNet models
    densenet121,
    densenet169,
    # EfficientNet models
    efficientnet_b0,
    efficientnet_b2,
    efficientnet_b3,
    efficientnet_b4,
    efficientnet_b5,
    # ResNet models
    resnet34,
    resnet50,
)


def create_offline_cache_dir():
    """Crear directorio para cache offline de modelos"""
    cache_dir = Path("./pretrained_models_cache")
    cache_dir.mkdir(exist_ok=True)

    # Configurar variables de entorno para usar cache local
    os.environ["TORCH_HOME"] = str(cache_dir.absolute())
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir.absolute())

    print(f"📁 Cache de modelos configurado en: {cache_dir.absolute()}")
    return cache_dir


def download_model(model_func, weights_class, model_name):
    """Descargar un modelo específico"""
    try:
        print(f"⬇️  Descargando {model_name}...")

        # Descargar modelo con pesos preentrenados
        model = model_func(weights=weights_class.DEFAULT)

        # Verificar que el modelo se cargó correctamente
        total_params = sum(p.numel() for p in model.parameters())
        model_size_mb = total_params * 4 / 1024 / 1024  # Asumiendo float32

        print(
            f"   ✅ {model_name} descargado - {total_params:,} parámetros ({model_size_mb:.1f} MB)"
        )

        # Limpiar memoria
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        return True

    except Exception as e:
        print(f"   ❌ Error descargando {model_name}: {e}")
        return False


def download_all_pretrained_models():
    """Descargar todos los modelos preentrenados necesarios"""

    print("🚀 DESCARGANDO MODELOS PREENTRENADOS PARA ENTRENAMIENTO OFFLINE")
    print("=" * 70)

    # Crear directorio de cache
    cache_dir = create_offline_cache_dir()

    # Lista de modelos a descargar
    models_to_download = [
        # EfficientNet family
        (efficientnet_b0, EfficientNet_B0_Weights, "EfficientNet-B0 (CSANetSmall)"),
        (efficientnet_b2, EfficientNet_B2_Weights, "EfficientNet-B2 (MARRNetMedical)"),
        (efficientnet_b3, EfficientNet_B3_Weights, "EfficientNet-B3 (CSANetMedical)"),
        (efficientnet_b4, EfficientNet_B4_Weights, "EfficientNet-B4 (MARRNetDeep)"),
        (efficientnet_b5, EfficientNet_B5_Weights, "EfficientNet-B5 (CSANetLarge)"),
        # ResNet family
        (resnet34, ResNet34_Weights, "ResNet-34 (AGCNNLite, DRFNetBaseline)"),
        (resnet50, ResNet50_Weights, "ResNet-50 (AGCNNMedical)"),
        # DenseNet family
        (densenet121, DenseNet121_Weights, "DenseNet-121 (CAMCLMedical)"),
        (densenet169, DenseNet169_Weights, "DenseNet-169 (CAMCLWide)"),
    ]

    # Estadísticas de descarga
    successful_downloads = 0
    failed_downloads = 0

    # Descargar cada modelo
    for model_func, weights_class, description in models_to_download:
        success = download_model(model_func, weights_class, description)
        if success:
            successful_downloads += 1
        else:
            failed_downloads += 1

    # Resumen final
    print("\n" + "=" * 70)
    print("📊 RESUMEN DE DESCARGA")
    print("=" * 70)
    print(f"✅ Modelos descargados exitosamente: {successful_downloads}")
    print(f"❌ Modelos con errores: {failed_downloads}")
    print(f"📁 Cache ubicado en: {cache_dir.absolute()}")

    # Calcular tamaño total del cache
    try:
        total_size = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
        total_size_mb = total_size / 1024 / 1024
        print(f"💾 Tamaño total del cache: {total_size_mb:.1f} MB")
    except:
        print("💾 No se pudo calcular el tamaño del cache")

    if failed_downloads == 0:
        print("\n🎉 ¡Todos los modelos descargados exitosamente!")
        print("🔒 Ahora puedes entrenar completamente offline")

        # Crear archivo de configuración offline
        create_offline_config()

    else:
        print(f"\n⚠️  {failed_downloads} modelos fallaron al descargar")
        print("Revisa tu conexión a internet y vuelve a intentar")

    return failed_downloads == 0


def create_offline_config():
    """Crear configuración para entrenamiento offline"""

    config_content = """# Configuración para entrenamiento offline
# Agregar estas líneas a tu script de entrenamiento

import os
from pathlib import Path

# Configurar cache offline de modelos
cache_dir = Path("./pretrained_models_cache").absolute()
os.environ['TORCH_HOME'] = str(cache_dir)
os.environ['TORCHVISION_CACHE_DIR'] = str(cache_dir)

print(f"🔒 Entrenamiento en modo offline - Cache: {cache_dir}")
"""

    config_file = Path("./offline_config.py")
    with open(config_file, "w") as f:
        f.write(config_content)

    print(f"📝 Configuración offline guardada en: {config_file}")


def verify_offline_capability():
    """Verificar que todos los modelos pueden cargarse offline"""
    print("\n🔍 VERIFICANDO CAPACIDAD OFFLINE")
    print("-" * 40)

    # Simular modo offline (sin conexión a internet)
    import urllib.request

    original_urlopen = urllib.request.urlopen

    def blocked_urlopen(*args, **kwargs):
        raise Exception("Internet bloqueado - modo offline")

    # Bloquear conexiones
    urllib.request.urlopen = blocked_urlopen

    try:
        # Intentar cargar cada modelo
        models_to_test = [
            (efficientnet_b3, EfficientNet_B3_Weights, "EfficientNet-B3"),
            (resnet50, ResNet50_Weights, "ResNet-50"),
            (densenet121, DenseNet121_Weights, "DenseNet-121"),
        ]

        all_offline_ready = True

        for model_func, weights_class, name in models_to_test:
            try:
                model = model_func(weights=weights_class.DEFAULT)
                print(f"   ✅ {name} - OK offline")
                del model
            except Exception as e:
                print(f"   ❌ {name} - Falla offline: {e}")
                all_offline_ready = False

        if all_offline_ready:
            print("\n🎉 Todos los modelos listos para entrenamiento offline!")
        else:
            print("\n⚠️  Algunos modelos no están disponibles offline")

    finally:
        # Restaurar conexión
        urllib.request.urlopen = original_urlopen

    return all_offline_ready


def show_usage_instructions():
    """Mostrar instrucciones de uso"""
    print("\n" + "=" * 70)
    print("📋 INSTRUCCIONES DE USO")
    print("=" * 70)

    print("\n1️⃣  ENTRENAR AGCNNMEDICAL OFFLINE:")
    print("""
    # Método 1: Usando variables de entorno
    export TORCH_HOME=./pretrained_models_cache
    export TORCHVISION_CACHE_DIR=./pretrained_models_cache

    python scripts/train_model.py \\
      model.name=AGCNNMedical \\
      experiment_suffix=agcnn_medical_offline \\
      training.batch_size=12 \\
      training.learning_rate=8e-5 \\
      training.num_epochs=150

    # Método 2: Modificando script directamente
    # Agregar al inicio de scripts/train_model.py:
    import os
    os.environ['TORCH_HOME'] = './pretrained_models_cache'
    os.environ['TORCHVISION_CACHE_DIR'] = './pretrained_models_cache'
    """)

    print("\n2️⃣  VERIFICAR MODELOS DISPONIBLES:")
    print("""
    python download_pretrained_models.py --verify
    """)

    print("\n3️⃣  TAMAÑO DEL CACHE:")
    print("""
    # El cache ocupa aproximadamente 500-800 MB
    # Puedes moverlo a otra ubicación si necesitas:
    mv pretrained_models_cache /path/to/your/storage/
    export TORCH_HOME=/path/to/your/storage/pretrained_models_cache
    """)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Descargar modelos preentrenados para entrenamiento offline"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Solo verificar modelos offline existentes",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./pretrained_models_cache",
        help="Directorio para cache de modelos",
    )

    args = parser.parse_args()

    # Configurar directorio de cache personalizado si se especifica
    if args.cache_dir != "./pretrained_models_cache":
        cache_dir = Path(args.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(cache_dir.absolute())
        os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir.absolute())

    if args.verify:
        # Solo verificar capacidad offline
        verify_offline_capability()
    else:
        # Descargar todos los modelos
        success = download_all_pretrained_models()

        if success:
            # Verificar que funcionan offline
            verify_offline_capability()

            # Mostrar instrucciones
            show_usage_instructions()

        return success


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️  Descarga interrumpida por el usuario")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Error crítico: {e}")
        sys.exit(1)
