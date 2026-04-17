# scripts/evaluate_model.py

import hydra
from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import pickle

from src.models.factory import get_model  # Usar la fábrica para cargar el modelo
from src.evaluation.metrics import (
    calculate_accuracy,
    calculate_f1_score,
    calculate_auc_roc,
    calculate_sensitivity_class_1,
    calculate_attention_alignment_metrics,
)
from src.anatomical_maps.gaussian_generator import generate_anatomical_prior_map
from src.utils.reproducibility import set_seed
from src.data.dataloaders import get_data_loaders # Importar la función para cargar dataloaders
from src.data.dataset import RetinalDataset # Asegurar que esté importado
from src.data.augmentation import get_val_augmentation # Asegurar que esté importado
from src.data.data_utils import load_dataset_paths 
def load_model_and_checkpoint(model_name, checkpoint_path, num_classes=5, device="cpu"):
    """Carga un modelo específico y sus pesos desde un checkpoint de PyTorch Lightning."""
    # Usar la fábrica para instanciar el modelo
    model = get_model(model_name, num_classes=num_classes)

    # Cargar el checkpoint de PyTorch Lightning
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # --- EXTRAER EL STATE_DICT DEL MODELO ---
    # El checkpoint de PL contiene un diccionario más grande.
    # La parte que nos interesa es 'state_dict'
    if "state_dict" in checkpoint:
        model_state_dict = checkpoint["state_dict"]
    else:
        # Si no tiene 'state_dict', asumir que TODO el checkpoint es el state_dict (poco común)
        model_state_dict = checkpoint
    # ------------------------------

    # --- REMOVER EL PREFIJO "model." SI EXISTE Y FILTRAR KEYS NO DESEADAS ---
    # PyTorch Lightning puede guardar el estado del modelo con un prefijo si el modelo
    # está anidado dentro del LightningModule (como self.model = your_model_instance).
    # Tambien puede guardar otros componentes del LightningModule (como self.loss_fn).
    new_state_dict = {}
    for key, value in model_state_dict.items():
        # Verificar si la clave comienza con "model."
        if key.startswith("model."):
            # Remover el prefijo "model."
            new_key = key[6:]  # Quita los primeros 6 caracteres ("model.")
        else:
            # Si no tiene el prefijo, mantener la clave como está
            new_key = key

        # Filtrar claves que no pertenecen al modelo en sí
        # Por ejemplo, claves que empiezan con "loss_fn.", "trainer.", etc.
        # Ajusta este filtro según los componentes específicos de tu LightningModule
        if not new_key.startswith("loss_fn."): # <-- Añadir esta condición
             new_state_dict[new_key] = value
        # Opcional: puedes añadir más condiciones if not new_key.startswith("otro_componente.")
    # ----------------------------------------------

    # Cargar el state_dict corregido y filtrado en el modelo
    model.load_state_dict(new_state_dict)
    # -----------------------------------------------------------------------------

    model.to(device)
    model.eval() # Importante: poner en modo evaluación
    return model


def evaluate_model(
    model,
    dataloader,
    anatomical_prior_func,
    device,
    num_classes=5,
    model_type="standard",
):
    """
    Evalúa un modelo en un dataloader completo.
    model_type: 'standard' (CSANet, AGCNN, etc.) o 'camcl' (tiene salidas múltiples)
    """
    all_preds = []
    all_labels = []
    all_probabilities = []
    all_attention_maps = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluando"):
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            # Generar prior anatómico para el batch
            # (En la práctica, esto podría ser precalculado o basado en landmarks detectados)
            anatomical_prior = anatomical_prior_func(
                height=images.shape[2], width=images.shape[3], device=device
            ).expand(images.shape[0], -1, -1, -1)  # [B, 1, H, W]

            if model_type == "camcl":
                # El modelo CAMCL tiene una salida adicional
                cls_logits, embeddings, cam_features, attention_maps = model(
                    images, anatomical_prior
                )
                logits = cls_logits  # Usamos la salida de clasificación
            else:
                logits, attention_maps = model(images, anatomical_prior)

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_attention_maps.append(attention_maps)  # Lista de dicts

    all_preds = torch.tensor(all_preds)
    all_labels = torch.tensor(all_labels)
    all_probabilities = torch.tensor(all_probabilities)

    # Calcular métricas
    accuracy = calculate_accuracy(all_labels, all_preds)
    f1_macro = calculate_f1_score(all_labels, all_preds, average="macro")
    auc_roc_macro = calculate_auc_roc(all_labels, all_probabilities, num_classes)
    sensitivity_class_1 = calculate_sensitivity_class_1(all_labels, all_preds)

    # Calcular métricas de alineación de atención (si hay mapas)
    if all_attention_maps:
        # Combinar mapas de atención de todos los batches
        combined_attention_maps = {}
        for key in all_attention_maps[
            0
        ].keys():  # Suponiendo que todos los dicts tienen las mismas claves
            combined_attention_maps[key] = torch.cat(
                [batch_maps[key] for batch_maps in all_attention_maps], dim=0
            )

        # Generar prior anatómico global para cálculo de métricas
        # (Usamos el tamaño promedio de las imágenes evaluadas)
        # Obtenemos el tamaño de la primera imagen del dataset o lo pasamos como cfg
        # Suponiendo que cfg.dataset.image_size es correcto
        avg_height = cfg.dataset.image_size[1] # Usar cfg
        avg_width = cfg.dataset.image_size[0]
        global_prior = anatomical_prior_func(avg_height, avg_width, device=device)

        # Expandir prior para todos los samples
        global_prior_expanded = global_prior.expand(all_labels.shape[0], -1, -1, -1)

        dice, iou = calculate_attention_alignment_metrics(
            combined_attention_maps, global_prior_expanded
        )
    else:
        dice, iou = float("nan"), float("nan")

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "auc_roc_macro": auc_roc_macro,
        "sensitivity_class_1": sensitivity_class_1,
        "dice_attention_anatomy": dice,
        "iou_attention_anatomy": iou,
    }


@hydra.main(config_path="../config", config_name="config", version_base=None) # Usar config maestro
def main(cfg: DictConfig):
    print("Configurando entorno...")
    set_seed(cfg.reproducibility.seed)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # Cargar modelo usando Hydra overrides
    model_name = cfg.model.name  # Usar cfg.model.name de la configuración
    checkpoint_path = cfg.eval.checkpoint_path # Suponer que hay una sección eval en config
    model = load_model_and_checkpoint(
        model_name, checkpoint_path, cfg.dataset.num_classes, device
    )

    # Cargar dataloader de TEST (o validación si se prefiere)
    print("Cargando datos de test...")
    # Suponiendo que tienes load_dataset_paths (igual que en train_model.py)
    from src.data.data_utils import load_dataset_paths  # Asumiendo que está en dataset.py
    # O crear una función auxiliar para cargar paths de test
    # test_data_paths = load_dataset_paths(cfg.dataset.paths.test_dir)
    # _, _, test_loader = get_data_loaders(...) # Usar solo test_loader

    # O reutilizar la lógica de train_model.py para cargar datos
    # Copiamos la parte relevante aquí
    test_data_paths = load_dataset_paths(cfg.paths.test_dir)# Asumiendo que load_dataset_paths está definido
    # Creamos dataloaders dummy para train/val solo para poder llamar a get_data_loaders
    # (Idealmente, get_data_loaders debería aceptar solo test_data_paths si solo se necesita test_loader)
    # Por ahora, creamos dummy para train/val
    dummy_train_paths = {'image_paths': [], 'labels': []}
    dummy_val_paths = {'image_paths': [], 'labels': []}
    _, _, test_loader = get_data_loaders(
        dummy_train_paths,
        dummy_val_paths,
        test_data_paths,
        batch_size=cfg.training.batch_size, # Usar batch_size de training o definir uno específico para evaluación
        num_workers=cfg.hardware.num_workers
    )

    # OJO: Si get_data_loaders requiere que los paths no estén vacíos, necesitas implementar una versión
    # que solo cree el test_loader. Por ejemplo, una función get_test_loader.
    # Por ahora, asumimos que get_data_loaders puede manejar listas vacías para train/val si se desea solo test_loader.
    # Si no, hay que crear una función específica.

    # Alternativa: Crear un DataLoader solo para test
    # test_dataset = RetinalDataset(test_data_paths['image_paths'], test_data_paths['labels'], transform=get_val_augmentation())
    # test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.hardware.num_workers, pin_memory=True)

    # Usando la alternativa directa:
    test_dataset = RetinalDataset(
        test_data_paths['image_paths'],
        test_data_paths['labels'],
        transform=get_val_augmentation() # Usar transformación de validación/test
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False, # No mezclar para evaluación
        num_workers=cfg.hardware.num_workers,
        pin_memory=True,
        persistent_workers=True
    )


    print("Iniciando evaluación...")
    results = evaluate_model(
        model,
        test_loader, # Usar test_loader
        generate_anatomical_prior_map,
        device,
        num_classes=cfg.dataset.num_classes,
        model_type="standard",  # Cambiar a 'camcl' si se evalúa CAMCLMedical
    )

    print("\n--- Resultados de Evaluación (TEST) ---")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    # Guardar resultados
    # Crear un directorio específico para esta evaluación si no existe
    exp_name = f"eval_{model_name}_on_test"
    results_dir = os.path.join(cfg.paths.output_dir, exp_name)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "test_results.pkl")
    with open(results_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Resultados guardados en: {results_path}")


if __name__ == "__main__":
    main()
