# split_dataset.py

import os
import shutil
from sklearn.model_selection import train_test_split
import argparse


def split_dataset(root_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Divide un dataset en subdirectorios train, val, test manteniendo la estructura de clases.

    Args:
        root_dir (str): Directorio raíz del dataset (e.g., DATOS_MEDICALLY_AUGMENTED).
        train_ratio (float): Proporción para entrenamiento (por defecto 0.7).
        val_ratio (float): Proporción para validación (por defecto 0.15).
        test_ratio (float): Proporción para prueba (por defecto 0.15).
        seed (int): Semilla para reproducibilidad (por defecto 42).
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Las proporciones de división deben sumar 1.0")

    # Crear directorios train, val, test dentro del root_dir
    splits = ["train", "val", "test"]
    for split in splits:
        split_dir = os.path.join(root_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        # Crear subdirectorios de clase dentro de cada split
        for class_name in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_name)
            if os.path.isdir(class_path) and class_name not in splits:
                split_class_dir = os.path.join(split_dir, class_name)
                os.makedirs(split_class_dir, exist_ok=True)

    # Iterar sobre cada subdirectorio de clase (0, 1, 2, 3, 4)
    for class_name in os.listdir(root_dir):
        class_path = os.path.join(root_dir, class_name)
        if os.path.isdir(class_path) and class_name not in splits:
            print(f"Procesando clase: {class_name}")

            # Obtener lista de archivos de imagen
            image_files = [
                f
                for f in os.listdir(class_path)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]

            # Etiquetas no son necesarias para train_test_split en este caso, pero se pueden pasar si es útil
            # Usamos stratify=labels para asegurar distribución equilibrada, pero aquí no es estrictamente necesario
            # ya que la división se hace dentro de cada clase individualmente.
            # Dividir en train + (val + test)
            train_files, temp_files = train_test_split(
                image_files, test_size=(val_ratio + test_ratio), random_state=seed
            )

            # Dividir temp en val y test
            val_ratio_of_temp = val_ratio / (val_ratio + test_ratio)
            val_files, test_files = train_test_split(
                temp_files, test_size=(1 - val_ratio_of_temp), random_state=seed
            )

            # Copiar archivos a los directorios correspondientes
            def copy_files(file_list, split_name):
                src_class_dir = class_path
                dst_class_dir = os.path.join(root_dir, split_name, class_name)
                for file in file_list:
                    src_file = os.path.join(src_class_dir, file)
                    dst_file = os.path.join(dst_class_dir, file)
                    # Usar shutil.copy2 para preservar metadatos
                    shutil.copy2(src_file, dst_file)

            copy_files(train_files, "train")
            copy_files(val_files, "val")
            copy_files(test_files, "test")

            print(f"  - Train: {len(train_files)} archivos")
            print(f"  - Val: {len(val_files)} archivos")
            print(f"  - Test: {len(test_files)} archivos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Divide un dataset en train/val/test.")
    parser.add_argument(
        "--root_dir", type=str, required=True, help="Directorio raíz del dataset."
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Proporción para entrenamiento (default: 0.7).",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Proporción para validación (default: 0.15).",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.15,
        help="Proporción para prueba (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla para reproducibilidad (default: 42).",
    )

    args = parser.parse_args()

    split_dataset(
        root_dir=args.root_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
