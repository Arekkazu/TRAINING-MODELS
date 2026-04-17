#!/usr/bin/env python3
"""
Script de entrenamiento offline mejorado con verificación automática de modelos preentrenados.
Este script verifica que todos los modelos estén disponibles localmente antes de iniciar el entrenamiento.
"""

import os
import sys
import warnings
from pathlib import Path

# Suprimir warnings innecesarios
warnings.filterwarnings("ignore", category=UserWarning)


def setup_offline_environment():
    """Configurar entorno offline y verificar disponibilidad de modelos"""
    print("🔧 CONFIGURANDO ENTORNO OFFLINE")
    print("=" * 50)

    # Configurar paths
    project_root = Path(__file__).parent.absolute()
    cache_dir = project_root / "pretrained_models_cache"

    # Configurar variables de entorno
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"  # Hugging Face offline
    os.environ["TRANSFORMERS_OFFLINE"] = "1"  # Transformers offline

    print(f"📁 Cache configurado: {cache_dir}")

    # Verificar si existe el cache
    if not cache_dir.exists():
        print("❌ Cache de modelos no encontrado")
        print("💡 Ejecuta primero: python download_pretrained_models.py")
        return False

    # Verificar contenido del cache
    checkpoints_dir = cache_dir / "hub" / "checkpoints"
    if not checkpoints_dir.exists():
        print("❌ Directorio de checkpoints no encontrado")
        print("💡 Ejecuta primero: python download_pretrained_models.py")
        return False

    # Lista de modelos requeridos
    required_models = {
        "efficientnet_b0_rwightman-7f5810bc.pth": "EfficientNet-B0",
        "efficientnet_b2_rwightman-c35c1473.pth": "EfficientNet-B2",
        "efficientnet_b3_rwightman-b3899882.pth": "EfficientNet-B3",
        "efficientnet_b4_rwightman-23ab8bcd.pth": "EfficientNet-B4",
        "efficientnet_b5_lukemelas-1a07897c.pth": "EfficientNet-B5",
        "resnet34-b627a593.pth": "ResNet-34",
        "resnet50-11ad3fa6.pth": "ResNet-50",
        "densenet121-a639ec97.pth": "DenseNet-121",
        "densenet169-b2777c0a.pth": "DenseNet-169",
    }

    # Verificar cada modelo
    missing_models = []
    total_size = 0

    for filename, model_name in required_models.items():
        model_path = checkpoints_dir / filename
        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 * 1024)
            total_size += size_mb
            print(f"   ✅ {model_name:<20} ({size_mb:.1f} MB)")
        else:
            missing_models.append(model_name)
            print(f"   ❌ {model_name:<20} (No encontrado)")

    if missing_models:
        print(f"\n❌ Faltan {len(missing_models)} modelos:")
        for model in missing_models:
            print(f"   - {model}")
        print("\n💡 Ejecuta: python download_pretrained_models.py")
        return False

    print(f"\n✅ Todos los modelos disponibles ({total_size:.1f} MB total)")
    print("🔒 Entrenamiento offline listo")
    return True


def verify_offline_functionality():
    """Verificar que los modelos funcionan correctamente offline"""
    print("\n🧪 VERIFICANDO FUNCIONALIDAD OFFLINE")
    print("=" * 50)

    try:
        # Importar después de configurar el entorno
        # Simular desconexión de internet
        import urllib.request

        import torch
        import torchvision.models as models

        original_urlopen = urllib.request.urlopen

        def blocked_urlopen(*args, **kwargs):
            raise Exception("Internet bloqueado - verificando modo offline")

        urllib.request.urlopen = blocked_urlopen

        # Probar carga de modelos críticos
        test_models = [
            (models.efficientnet_b3, "EfficientNet-B3"),
            (models.resnet50, "ResNet-50"),
            (models.densenet121, "DenseNet-121"),
        ]

        all_working = True

        for model_func, name in test_models:
            try:
                model = model_func(weights="DEFAULT")
                print(f"   ✅ {name} - Carga offline OK")
                del model  # Liberar memoria
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            except Exception as e:
                print(f"   ❌ {name} - Error: {str(e)[:50]}...")
                all_working = False

        # Restaurar conexión
        urllib.request.urlopen = original_urlopen

        if all_working:
            print("\n🎉 Verificación offline exitosa")
            return True
        else:
            print("\n⚠️  Algunos modelos no funcionan offline")
            return False

    except ImportError as e:
        print(f"❌ Error importando dependencias: {e}")
        return False
    except Exception as e:
        print(f"❌ Error durante verificación: {e}")
        return False


def check_gpu_availability():
    """Verificar disponibilidad de GPU"""
    print("\n🖥️  VERIFICANDO HARDWARE")
    print("=" * 50)

    try:
        import torch

        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            current_gpu = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(current_gpu)
            gpu_memory = (
                torch.cuda.get_device_properties(current_gpu).total_memory / 1024**3
            )

            print(f"✅ GPU disponible: {gpu_name}")
            print(f"   Memoria total: {gpu_memory:.1f} GB")
            print(f"   GPUs detectadas: {gpu_count}")

            # Verificar memoria disponible
            torch.cuda.empty_cache()
            memory_allocated = torch.cuda.memory_allocated(current_gpu) / 1024**3
            memory_cached = torch.cuda.memory_reserved(current_gpu) / 1024**3

            print(f"   Memoria en uso: {memory_allocated:.1f} GB")
            print(f"   Memoria cache: {memory_cached:.1f} GB")

            return True, gpu_name
        else:
            print("⚠️  GPU no disponible - usando CPU")
            print("   El entrenamiento será significativamente más lento")
            return False, "CPU"

    except Exception as e:
        print(f"❌ Error verificando GPU: {e}")
        return False, "Unknown"


def run_training_with_model(model_name, **kwargs):
    """Ejecutar entrenamiento con modelo específico"""
    print(f"\n🚀 INICIANDO ENTRENAMIENTO: {model_name}")
    print("=" * 70)

    try:
        # Agregar path del proyecto
        project_root = Path(__file__).parent.absolute()
        sys.path.insert(0, str(project_root))

        # Importar módulos necesarios
        import hydra
        from omegaconf import DictConfig, OmegaConf

        from scripts.train_model import main as train_main

        # Configurar hydra para usar config específico
        config_path = project_root / "config"

        if not config_path.exists():
            print(f"❌ Directorio de configuración no encontrado: {config_path}")
            return False

        print(f"📋 Usando configuración: {config_path}")
        print(f"🎯 Modelo seleccionado: {model_name}")

        # Ejecutar entrenamiento
        with hydra.initialize(config_path=str(config_path.relative_to(project_root))):
            cfg = hydra.compose(config_name="config")

            # Sobrescribir modelo si se especifica
            if model_name:
                cfg.model.name = model_name

            # Aplicar kwargs adicionales
            for key, value in kwargs.items():
                if "." in key:
                    # Manejar claves anidadas como 'training.batch_size'
                    keys = key.split(".")
                    current = cfg
                    for k in keys[:-1]:
                        if k not in current:
                            current[k] = {}
                        current = current[k]
                    current[keys[-1]] = value
                else:
                    cfg[key] = value

            print("🔧 Configuración final:")
            print(f"   Modelo: {cfg.model.name}")
            print(f"   Épocas: {cfg.training.num_epochs}")
            print(f"   Batch size: {cfg.training.batch_size}")
            print(f"   Learning rate: {cfg.training.learning_rate}")

            # Ejecutar entrenamiento
            train_main(cfg)

        print(f"\n🎉 Entrenamiento de {model_name} completado exitosamente")
        return True

    except Exception as e:
        print(f"\n❌ Error durante entrenamiento de {model_name}: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    """Función principal"""
    print("🤖 ENTRENAMIENTO OFFLINE - DIAGNÓSTICO DE RETINA")
    print("=" * 70)

    # 1. Configurar entorno offline
    if not setup_offline_environment():
        print("\n❌ Fallo en configuración offline")
        sys.exit(1)

    # 2. Verificar funcionalidad offline
    if not verify_offline_functionality():
        print("\n❌ Fallo en verificación offline")
        sys.exit(1)

    # 3. Verificar hardware
    gpu_available, gpu_name = check_gpu_availability()

    # 4. Mostrar opciones disponibles
    print("\n📋 MODELOS DISPONIBLES PARA ENTRENAR")
    print("=" * 50)

    available_models = {
        "1": ("AGCNNMedical", "ResNet-50 + Atención Espacial"),
        "2": ("CSANetMedical", "EfficientNet-B3 + CSA"),
        "3": ("MARRNetMedical", "EfficientNet-B2 + MARR"),
        "4": ("CAMCLMedical", "DenseNet-121 + CAMCL"),
        "5": ("CSANetLarge", "EfficientNet-B5 + CSA (Pesado)"),
        "6": ("AGCNNLite", "ResNet-34 + Atención (Ligero)"),
        "7": ("DRFNetBaseline", "ResNet-34 Baseline"),
    }

    for key, (name, description) in available_models.items():
        print(f"   {key}. {name:<20} - {description}")

    # 5. Selección de modelo
    print(f"\n{'=' * 50}")
    choice = input(
        "Selecciona un modelo (1-7) o presiona Enter para usar AGCNNMedical: "
    ).strip()

    if not choice:
        choice = "1"  # Default

    if choice not in available_models:
        print("❌ Selección inválida")
        sys.exit(1)

    selected_model, description = available_models[choice]

    # 6. Configuración de entrenamiento
    print(f"\n🎯 CONFIGURANDO ENTRENAMIENTO: {selected_model}")
    print("=" * 50)

    # Configuración recomendada por modelo
    model_configs = {
        "AGCNNMedical": {"training.batch_size": 12, "training.learning_rate": 8e-5},
        "CSANetMedical": {"training.batch_size": 8, "training.learning_rate": 5e-5},
        "MARRNetMedical": {"training.batch_size": 10, "training.learning_rate": 6e-5},
        "CAMCLMedical": {"training.batch_size": 16, "training.learning_rate": 1e-4},
        "CSANetLarge": {"training.batch_size": 4, "training.learning_rate": 3e-5},
        "AGCNNLite": {"training.batch_size": 20, "training.learning_rate": 1e-4},
        "DRFNetBaseline": {"training.batch_size": 16, "training.learning_rate": 1e-4},
    }

    config = model_configs.get(selected_model, {})

    # Ajustar batch size según GPU
    if not gpu_available:
        # Reducir batch size para CPU
        current_batch_size = config.get("training.batch_size", 8)
        config["training.batch_size"] = max(1, current_batch_size // 4)
        print(f"⚠️  Batch size reducido a {config['training.batch_size']} para CPU")

    # Mostrar configuración
    print(f"📊 Configuración para {selected_model}:")
    for key, value in config.items():
        print(f"   {key}: {value}")

    # 7. Confirmar y ejecutar
    print(f"\n🚀 ¿Iniciar entrenamiento de {selected_model}?")
    confirm = (
        input("Presiona Enter para continuar o 'n' para cancelar: ").strip().lower()
    )

    if confirm == "n":
        print("❌ Entrenamiento cancelado")
        sys.exit(0)

    # 8. Ejecutar entrenamiento
    success = run_training_with_model(selected_model, **config)

    if success:
        print(f"\n🎉 ¡Entrenamiento de {selected_model} completado exitosamente!")
        print(f"📁 Revisa los resultados en: outputs/exp_{selected_model}_*")
    else:
        print(f"\n❌ Entrenamiento de {selected_model} falló")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Entrenamiento interrumpido por el usuario")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Error crítico: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
