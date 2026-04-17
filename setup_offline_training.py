#!/usr/bin/env python3
"""
Script para configurar automáticamente el entrenamiento offline en todos los scripts del proyecto.
Este script modifica los archivos existentes para incluir la configuración offline automática.
"""

import os
import shutil
import sys
from pathlib import Path


def backup_file(file_path):
    """Crear backup de un archivo antes de modificarlo"""
    backup_path = f"{file_path}.backup"
    if not os.path.exists(backup_path):
        shutil.copy2(file_path, backup_path)
        return backup_path
    return backup_path


def add_offline_config_to_file(file_path, force=False):
    """Agregar configuración offline al inicio de un archivo Python"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Verificar si ya tiene configuración offline
        if "TORCH_HOME" in content and not force:
            print(f"   ✅ {file_path} ya tiene configuración offline")
            return True

        # Crear backup
        backup_path = backup_file(file_path)
        print(f"   💾 Backup creado: {backup_path}")

        # Configuración offline a agregar
        offline_config = '''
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

'''

        # Encontrar dónde insertar la configuración
        lines = content.split("\n")
        insert_index = 0

        # Buscar después del shebang y docstring inicial
        in_docstring = False
        for i, line in enumerate(lines):
            stripped = line.strip()

            # Saltar shebang
            if stripped.startswith("#!"):
                insert_index = i + 1
                continue

            # Manejar docstrings
            if stripped.startswith('"""') or stripped.startswith("'''"):
                if not in_docstring:
                    in_docstring = True
                    continue
                else:
                    in_docstring = False
                    insert_index = i + 1
                    break

            # Si encontramos un import, insertar antes
            if stripped.startswith("import ") or stripped.startswith("from "):
                if not in_docstring:
                    insert_index = i
                    break

        # Insertar configuración offline
        lines.insert(insert_index, offline_config)
        new_content = "\n".join(lines)

        # Escribir archivo modificado
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(new_content)

        print(f"   ✅ {file_path} actualizado con configuración offline")
        return True

    except Exception as e:
        print(f"   ❌ Error modificando {file_path}: {e}")
        return False


def update_training_scripts():
    """Actualizar todos los scripts de entrenamiento"""
    print("🔧 ACTUALIZANDO SCRIPTS DE ENTRENAMIENTO")
    print("=" * 60)

    project_root = Path(__file__).parent.absolute()

    # Lista de archivos a actualizar
    training_files = [
        "train_agcnn_offline.py",
        "scripts/train_model.py",
        "test_models_final.py",
        "export_camcl_medical.py",
    ]

    updated_files = []
    failed_files = []

    for file_path in training_files:
        full_path = project_root / file_path

        if not full_path.exists():
            print(f"   ⚠️  {file_path} no encontrado, saltando...")
            continue

        print(f"\n📝 Actualizando {file_path}...")

        if add_offline_config_to_file(full_path):
            updated_files.append(file_path)
        else:
            failed_files.append(file_path)

    # Actualizar archivos en src/ que podrían cargar modelos
    src_dir = project_root / "src"
    if src_dir.exists():
        print(f"\n📁 Buscando archivos en src/...")

        # Buscar archivos que podrían cargar modelos
        model_files = list(src_dir.rglob("*.py"))

        for file_path in model_files:
            # Solo actualizar archivos que parecen cargar modelos
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                # Verificar si el archivo carga modelos preentrenados
                model_loading_patterns = [
                    "models.resnet",
                    "models.efficientnet",
                    "models.densenet",
                    "weights=",
                    "pretrained=True",
                    "torchvision.models",
                ]

                if any(pattern in content for pattern in model_loading_patterns):
                    rel_path = file_path.relative_to(project_root)
                    print(f"\n📝 Actualizando {rel_path}...")

                    if add_offline_config_to_file(file_path):
                        updated_files.append(str(rel_path))
                    else:
                        failed_files.append(str(rel_path))

            except Exception as e:
                print(f"   ⚠️  Error leyendo {file_path}: {e}")

    return updated_files, failed_files


def create_offline_environment_check():
    """Crear script para verificar el entorno offline"""
    print("\n🔍 CREANDO SCRIPT DE VERIFICACIÓN")
    print("=" * 50)

    check_script_content = '''#!/usr/bin/env python3
"""
Script para verificar que el entorno offline está correctamente configurado
"""

import os
import sys
from pathlib import Path


def check_offline_environment():
    """Verificar configuración offline"""
    print("🔍 VERIFICANDO ENTORNO OFFLINE")
    print("=" * 40)

    project_root = Path(__file__).parent.absolute()
    cache_dir = project_root / "pretrained_models_cache"

    # Verificar cache directory
    if not cache_dir.exists():
        print("❌ Cache directory no encontrado")
        print("💡 Ejecuta: python download_pretrained_models.py")
        return False

    # Verificar contenido
    checkpoints = list(cache_dir.rglob("*.pth"))
    if not checkpoints:
        print("❌ No hay modelos en cache")
        print("💡 Ejecuta: python download_pretrained_models.py")
        return False

    print(f"✅ Cache encontrado: {cache_dir}")
    print(f"📦 Modelos en cache: {len(checkpoints)}")

    # Verificar variables de entorno
    torch_home = os.environ.get("TORCH_HOME")
    torchvision_cache = os.environ.get("TORCHVISION_CACHE_DIR")

    if torch_home and torchvision_cache:
        print("✅ Variables de entorno configuradas")
    else:
        print("⚠️  Variables de entorno no configuradas")
        print("💡 Ejecuta tus scripts para configurar automáticamente")

    # Verificar importación de torch
    try:
        import torch
        import torchvision
        print("✅ PyTorch importado correctamente")

        if torch.cuda.is_available():
            print(f"✅ GPU disponible: {torch.cuda.get_device_name()}")
        else:
            print("⚠️  GPU no disponible, usando CPU")

    except ImportError as e:
        print(f"❌ Error importando PyTorch: {e}")
        return False

    return True


def test_model_loading():
    """Probar carga de modelos offline"""
    print("\\n🧪 PROBANDO CARGA DE MODELOS")
    print("=" * 40)

    try:
        import torch
        import torchvision.models as models

        # Configurar cache si no está configurado
        if not os.environ.get("TORCH_HOME"):
            cache_dir = Path(__file__).parent / "pretrained_models_cache"
            os.environ["TORCH_HOME"] = str(cache_dir)
            os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)

        # Probar modelos clave
        test_models = [
            (models.resnet50, "ResNet-50"),
            (models.efficientnet_b3, "EfficientNet-B3"),
            (models.densenet121, "DenseNet-121"),
        ]

        for model_func, name in test_models:
            try:
                model = model_func(weights="DEFAULT")
                print(f"   ✅ {name} - OK")
                del model
            except Exception as e:
                print(f"   ❌ {name} - Error: {str(e)[:50]}...")
                return False

        return True

    except Exception as e:
        print(f"❌ Error durante prueba: {e}")
        return False


if __name__ == "__main__":
    print("🤖 VERIFICACIÓN DE ENTORNO OFFLINE")
    print("=" * 50)

    env_ok = check_offline_environment()
    model_ok = test_model_loading() if env_ok else False

    if env_ok and model_ok:
        print("\\n🎉 ¡Entorno offline listo para entrenar!")
        sys.exit(0)
    else:
        print("\\n❌ Hay problemas con el entorno offline")
        sys.exit(1)
'''

    check_script_path = Path(__file__).parent / "check_offline_environment.py"

    try:
        with open(check_script_path, "w", encoding="utf-8") as f:
            f.write(check_script_content)

        # Hacer ejecutable
        os.chmod(check_script_path, 0o755)

        print(f"✅ Script de verificación creado: {check_script_path}")
        return True

    except Exception as e:
        print(f"❌ Error creando script de verificación: {e}")
        return False


def create_training_launcher():
    """Crear script launcher para entrenamientos offline"""
    print("\n🚀 CREANDO LAUNCHER DE ENTRENAMIENTO")
    print("=" * 50)

    launcher_content = '''#!/usr/bin/env python3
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
'''

    launcher_path = Path(__file__).parent / "train_offline_launcher.py"

    try:
        with open(launcher_path, "w", encoding="utf-8") as f:
            f.write(launcher_content)

        os.chmod(launcher_path, 0o755)

        print(f"✅ Launcher creado: {launcher_path}")
        return True

    except Exception as e:
        print(f"❌ Error creando launcher: {e}")
        return False


def show_usage_instructions(updated_files):
    """Mostrar instrucciones de uso"""
    print("\n" + "=" * 70)
    print("📋 CONFIGURACIÓN OFFLINE COMPLETADA")
    print("=" * 70)

    print(f"\n✅ Archivos actualizados: {len(updated_files)}")
    for file in updated_files:
        print(f"   - {file}")

    print("\n🚀 CÓMO USAR EL ENTRENAMIENTO OFFLINE:")
    print("-" * 50)

    print("\n1️⃣  VERIFICAR ENTORNO:")
    print("   python check_offline_environment.py")

    print("\n2️⃣  ENTRENAR CON LAUNCHER:")
    print("   python train_offline_launcher.py --model AGCNNMedical")
    print("   python train_offline_launcher.py --model CSANetMedical --batch-size 8")

    print("\n3️⃣  ENTRENAR MANUALMENTE:")
    print("   python scripts/train_model.py model.name=AGCNNMedical")

    print("\n4️⃣  ENTRENAR CON SCRIPT INTERACTIVO:")
    print("   python train_offline_ready.py")

    print("\n💡 NOTAS IMPORTANTES:")
    print("   - Los scripts ahora configuran automáticamente el cache offline")
    print("   - Se crearon backups (.backup) de los archivos originales")
    print("   - El cache ocupa ~560 MB en pretrained_models_cache/")
    print("   - Todos los entrenamientos funcionan sin conexión a internet")


def main():
    """Función principal"""
    print("🔧 CONFIGURADOR DE ENTRENAMIENTO OFFLINE")
    print("=" * 70)

    # Verificar que estamos en el directorio correcto
    if not os.path.exists("download_pretrained_models.py"):
        print("❌ Este script debe ejecutarse desde el directorio raíz del proyecto")
        print("💡 Cambia al directorio que contiene download_pretrained_models.py")
        sys.exit(1)

    # 1. Actualizar scripts de entrenamiento
    updated_files, failed_files = update_training_scripts()

    if failed_files:
        print(f"\n⚠️  {len(failed_files)} archivos fallaron:")
        for file in failed_files:
            print(f"   - {file}")

    # 2. Crear scripts auxiliares
    create_offline_environment_check()
    create_training_launcher()

    # 3. Mostrar instrucciones
    show_usage_instructions(updated_files)

    print(f"\n🎉 Configuración offline completada!")
    print("🔒 Ahora puedes entrenar completamente sin internet")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Configuración interrumpida por el usuario")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Error crítico: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
