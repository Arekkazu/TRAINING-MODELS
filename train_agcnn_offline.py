#!/usr/bin/env python3
"""
Script automático para entrenar AGCNNMedical completamente offline.
Descarga modelos preentrenados y luego entrena sin conexión a internet.
"""

import os
import subprocess
import sys
from pathlib import Path


def setup_offline_cache():
    """Configurar cache offline para modelos preentrenados"""
    cache_dir = Path("./pretrained_models_cache").absolute()

    # Crear directorio si no existe
    cache_dir.mkdir(exist_ok=True)

    # Configurar variables de entorno para usar cache local
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)

    print(f"🔒 Cache offline configurado: {cache_dir}")
    return cache_dir


def check_dependencies():
    """Verificar que todas las dependencias están instaladas"""
    print("🔍 Verificando dependencias...")

    try:
        import hydra
        import pytorch_lightning
        import torch
        import torchvision

        print("✅ Todas las dependencias están instaladas")
        return True
    except ImportError as e:
        print(f"❌ Error: Dependencia faltante - {e}")
        print("💡 Ejecuta: pip install -r requirements.txt")
        return False


def download_pretrained_models():
    """Descargar modelos preentrenados si no existen"""
    cache_dir = Path("./pretrained_models_cache")

    print("\n📦 DESCARGANDO MODELOS PREENTRENADOS")
    print("=" * 50)

    # Verificar si ya tenemos cache
    if cache_dir.exists() and list(cache_dir.glob("*")):
        print("✅ Cache de modelos ya existe")
        response = input("¿Volver a descargar? (y/N): ")
        if response.lower() != "y":
            print("📁 Usando cache existente")
            return True

    # Descargar modelos
    print("⬇️  Descargando modelos preentrenados...")
    try:
        result = subprocess.run(
            [sys.executable, "download_pretrained_models.py"],
            check=True,
            capture_output=True,
            text=True,
        )

        print("✅ Modelos preentrenados descargados exitosamente")
        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ Error descargando modelos: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False
    except FileNotFoundError:
        print("❌ Error: download_pretrained_models.py no encontrado")
        return False


def verify_data_directory():
    """Verificar que existe el directorio de datos"""
    data_dir = Path("./DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708")

    print("\n📂 Verificando datos de entrenamiento...")

    if not data_dir.exists():
        print("⚠️  Directorio de datos no encontrado")
        print(f"💡 Esperado: {data_dir}")
        response = input("¿Continuar sin verificar datos? (y/N): ")
        if response.lower() != "y":
            return False
    else:
        # Contar subdirectorios (clases)
        class_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
        print(f"✅ Datos encontrados - {len(class_dirs)} clases")

    return True


def train_agcnn_medical():
    """Entrenar AGCNNMedical con configuración optimizada"""

    print("\n🎯 INICIANDO ENTRENAMIENTO OFFLINE")
    print("=" * 50)

    # Parámetros de entrenamiento
    config = {
        "model.name": "AGCNNMedical",
        "experiment_suffix": "agcnn_offline_150ep",
        "training.batch_size": "12",
        "training.learning_rate": "8e-5",
        "training.num_epochs": "150",
        "training.early_stopping.patience": "15",
    }

    print("📊 Configuración de entrenamiento:")
    for key, value in config.items():
        print(f"   {key}: {value}")

    # Construir comando de entrenamiento
    cmd = [sys.executable, "scripts/train_model.py"]
    for key, value in config.items():
        cmd.append(f"{key}={value}")

    print(f"\n🚀 Ejecutando: {' '.join(cmd)}")
    print("")

    try:
        # Ejecutar entrenamiento
        result = subprocess.run(cmd, check=True)

        print("\n🎉 ¡ENTRENAMIENTO COMPLETADO EXITOSAMENTE!")
        return True

    except subprocess.CalledProcessError as e:
        print(f"\n❌ ENTRENAMIENTO FALLÓ (código de salida: {e.returncode})")
        return False
    except KeyboardInterrupt:
        print("\n⏹️  Entrenamiento interrumpido por el usuario")
        return False


def show_results():
    """Mostrar resultados del entrenamiento"""
    print("\n📋 RESULTADOS DEL ENTRENAMIENTO")
    print("=" * 50)

    # Buscar directorio del experimento
    experiments_dir = Path("./experiments")
    if experiments_dir.exists():
        agcnn_experiments = list(experiments_dir.glob("*AGCNNMedical*offline*"))

        if agcnn_experiments:
            # Usar el experimento más reciente
            latest_exp = max(agcnn_experiments, key=lambda x: x.stat().st_mtime)
            print(f"📁 Experimento: {latest_exp.name}")

            # Buscar checkpoints
            checkpoints_dir = latest_exp / "checkpoints"
            if checkpoints_dir.exists():
                checkpoints = list(checkpoints_dir.glob("*.ckpt"))
                if checkpoints:
                    print(f"🏆 Checkpoints encontrados: {len(checkpoints)}")

                    # Mostrar el mejor checkpoint
                    best_checkpoint = None
                    best_val_loss = float("inf")

                    for ckpt in checkpoints:
                        # Extraer validation loss del nombre si es posible
                        import re

                        match = re.search(r"val_loss[=_](\d+\.\d+)", ckpt.name)
                        if match:
                            val_loss = float(match.group(1))
                            if val_loss < best_val_loss:
                                best_val_loss = val_loss
                                best_checkpoint = ckpt

                    if best_checkpoint:
                        print(
                            f"🥇 Mejor modelo: {best_checkpoint.name} (val_loss: {best_val_loss:.4f})"
                        )

            # Mostrar próximos pasos
            print(f"\n🔄 PRÓXIMOS PASOS:")
            print(f"1. Ver progreso: tensorboard --logdir={latest_exp}")
            print(
                f"2. Exportar modelo: python export_camcl_medical.py --experiment {latest_exp}"
            )
            print(f"3. Evaluar modelo: python scripts/evaluate_model.py")
        else:
            print("⚠️  No se encontraron experimentos de AGCNNMedical")
    else:
        print("⚠️  Directorio experiments no encontrado")


def main():
    """Función principal del script"""

    print("🚀 ENTRENAMIENTO AUTOMÁTICO OFFLINE - AGCNNMedical")
    print("=" * 60)

    # Verificar que estamos en el directorio correcto
    if not Path("scripts/train_model.py").exists():
        print("❌ Error: Ejecuta este script desde el directorio raíz del proyecto")
        print("💡 Uso: cd qwen_extracted && python train_agcnn_offline.py")
        sys.exit(1)

    # Paso 1: Verificar dependencias
    if not check_dependencies():
        sys.exit(1)

    # Paso 2: Configurar cache offline
    setup_offline_cache()

    # Paso 3: Descargar modelos preentrenados
    if not download_pretrained_models():
        print("❌ Error descargando modelos preentrenados")
        sys.exit(1)

    # Paso 4: Verificar datos
    if not verify_data_directory():
        print("❌ Error verificando datos de entrenamiento")
        sys.exit(1)

    # Paso 5: Entrenar modelo
    success = train_agcnn_medical()

    # Paso 6: Mostrar resultados
    if success:
        show_results()
        print("\n✨ Script completado exitosamente")
    else:
        print("\n💥 Script falló durante el entrenamiento")
        print("\n🔍 Posibles causas:")
        print("   - Problemas con los datos")
        print("   - Memoria insuficiente")
        print("   - Cache de modelos corrupto")
        print("   - Configuración incorrecta")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Script interrumpido por el usuario")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Error crítico: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
