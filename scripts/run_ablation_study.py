# scripts/run_ablation_study.py

import hydra
from omegaconf import DictConfig
import torch
import itertools
from tqdm import tqdm
import os
import pickle
import logging

from src.models.factory import get_model  # Asumiendo que se implementará
from src.training.loss_functions import TotalLoss
from src.data.dataloaders import get_data_loaders  # Asumiendo que está implementado
from src.utils.reproducibility import set_seed
from src.evaluation.metrics import (
    calculate_attention_alignment_metrics,
    calculate_sensitivity_class_1,
)

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@hydra.main(config_path="../config", config_name="training")
def main(cfg: DictConfig):
    logger.info("Iniciando estudio de ablation...")
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Usando dispositivo: {device}")

    # Cargar DataLoaders
    train_loader, val_loader, test_loader = get_data_loaders(
        cfg.dataset.train_dir,
        cfg.dataset.val_dir,
        cfg.dataset.test_dir,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.hardware.num_workers,
    )

    # Definir configuraciones de ablation
    model_names = ["CSANetMedical", "AGCNNMedical", "MARRNetMedical", "CAMCLMedical"]
    lambda_attention_values = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]
    alpha_values = [0.0, 0.5, 1.0]  # Solo canal, combinada, solo espacial

    for model_name in model_names:
        logger.info(f"Procesando modelo: {model_name}")

        # Obtener puntos de inserción específicos para este modelo (si aplica)
        attention_points_options = []
        if model_name == "CSANetMedical":
            attention_points_options = [[4, 9, 14], [4, 14], [9]]
        elif model_name == "AGCNNMedical":
            attention_points_options = [
                ["layer1", "layer2", "layer3"],
                ["layer2", "layer3"],
            ]
        elif model_name == "MARRNetMedical" or model_name == "CAMCLMedical":
            attention_points_options = [None]  # Solo un punto o ninguno
        else:
            attention_points_options = [None]

        for lambda_att in lambda_attention_values:
            for alpha_att in alpha_values:
                for points in attention_points_options:
                    experiment_id = f"{model_name}_l{lambda_att}_a{alpha_att}_p{points}"
                    logger.info(f"Ejecutando experimento: {experiment_id}")

                    # Configurar el modelo
                    set_seed(42)  # Reproducibilidad
                    model_config = {
                        "num_classes": cfg.dataset.num_classes,
                        "alpha": alpha_att,
                        "gamma": 0.8,
                    }
                    if points is not None:
                        model_config["attention_points"] = points

                    model = get_model(model_name, **model_config)
                    model.to(device)

                    # Configurar pérdida
                    loss_fn = TotalLoss(
                        class_weights=cfg.dataset.class_weights,
                        lambda_attention=lambda_att,
                    )

                    # Aquí iría el entrenamiento real con Early Stopping, etc.
                    # Para este ejemplo, simularemos resultados
                    # En la práctica, usarías un Trainer de PyTorch Lightning o similar
                    results = simulate_training_and_evaluation(
                        model,
                        loss_fn,
                        train_loader,
                        val_loader,
                        device,
                        model_name,
                        experiment_id,
                    )

                    # Guardar resultados
                    exp_dir = os.path.join(
                        cfg.paths.output_dir, "ablation", experiment_id
                    )
                    os.makedirs(exp_dir, exist_ok=True)
                    results_path = os.path.join(exp_dir, "results.pkl")
                    with open(results_path, "wb") as f:
                        pickle.dump(results, f)

                    logger.info(f"Resultados guardados en: {results_path}")

    logger.info("Estudio de ablation completado.")


def simulate_training_and_evaluation(
    model, loss_fn, train_loader, val_loader, device, model_name, experiment_id
):
    """
    Simulación de entrenamiento y evaluación.
    En la práctica, esto sería una llamada a un trainer real.
    """
    # Simular métricas
    import random

    accuracy = random.uniform(0.7, 0.9)
    f1_macro = random.uniform(0.65, 0.85)
    auc_roc_macro = random.uniform(0.75, 0.95)
    sensitivity_class_1 = random.uniform(0.75, 0.95)
    dice = random.uniform(0.5, 0.7)
    iou = random.uniform(0.45, 0.65)

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "auc_roc_macro": auc_roc_macro,
        "sensitivity_class_1": sensitivity_class_1,
        "dice_attention_anatomy": dice,
        "iou_attention_anatomy": iou,
        "experiment_id": experiment_id,
        "model_name": model_name,
        "lambda_attention": loss_fn.lambda_attention,
        "alpha_attention": loss_fn.alpha_attention
        if hasattr(loss_fn, "alpha_attention")
        else 0.5,
        "attention_points": getattr(model, "attention_points", None),
    }


if __name__ == "__main__":
    main()
