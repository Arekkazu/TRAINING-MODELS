# scripts/export_model.py

import torch
import torch.nn as nn
import pytorch_lightning as pl
import hydra
from omegaconf import DictConfig

# --- CORRECCIÓN: Importar módulos necesarios ---
# Asumiendo que están en la estructura de tu proyecto
from src.models.architectures.csanet_medical import CSANetMedical # O el modelo que se entrenó
from src.training.loss_functions import TotalLoss # Asumiendo que es la pérdida usada en train_model.py
from src.utils.reproducibility import set_seed

# --- FIN CORRECCIÓN ---

# ... (resto de imports) ...

# --- ACTUALIZACIÓN: LightningModelWrapper debe coincidir con el modelo entrenado ---
class LightningModelWrapper(pl.LightningModule):
    """
    Clase que replica la estructura del LightningModule usado para entrenar el checkpoint.
    """
    def __init__(self, model_name, model_kwargs, loss_kwargs, learning_rate=1e-4):
        super().__init__()
        # Importante: Guardar hparams si se usaron para reconstrucción automática
        # self.save_hyperparameters() # Opcional, dependiendo de si se usó en el original

        # --- Instanciar el modelo interno ---
        # Usar la fábrica o instanciar directamente como en train_model.py
        # Asumiendo que get_model o la lógica de creación es consistente
        # Si usaste get_model en train_model.py:
        # self.model = get_model(model_name, **model_kwargs)
        # Si instanciaste directamente como en el ejemplo de train_model.py:
        if model_name == "CSANetMedical": # Asegúrate de manejar todos los nombres de modelos posibles
            self.model = CSANetMedical(**model_kwargs)
        else:
            raise ValueError(f"Modelo desconocido para exportación: {model_name}")
        # --- FIN Instanciar modelo ---

        # --- Instanciar la función de pérdida (esencial para coincidir con el checkpoint) ---
        # Esta línea es la clave: el modelo entrenado tenía este atributo.
        self.loss_fn = TotalLoss(**loss_kwargs)
        # Si el modelo entrenado NO tenía loss_fn como nn.Module, elimina esta línea.
        # Si tenía otra pérdida, cámbiala aquí.
        # Si no se usó un nn.Module para la pérdida en el modelo original (solo funciones en validation_step),
        # entonces este enfoque no funcionará directamente. Deberías revisar scripts/train_model.py
        # para ver cómo se definió el LightningModule original.
        # En el ejemplo de train_model.py que vimos antes, sí se creaba self.loss_fn como nn.Module.
        # ---
        
        self.learning_rate = learning_rate
        # Inicializar métricas si es necesario, aunque no se usen para la exportación directa
        # self.val_accuracy = # ...
        # self.val_f1 = # ...

    def forward(self, x, anatomical_prior=None):
        # Replicar la firma de forward del modelo original
        return self.model(x, anatomical_prior) # Asumiendo que CSANetMedical tiene esta firma

    # No es necesario implementar training_step, validation_step, etc., para la exportación

def export_model_from_checkpoint(checkpoint_path, output_model_path, model_name, model_kwargs, loss_kwargs):
    """
    Carga un checkpoint de PyTorch Lightning y exporta solo el modelo interno.

    Args:
        checkpoint_path (str): Ruta al archivo .ckpt de PyTorch Lightning.
        output_model_path (str): Ruta donde se guardará el modelo interno (e.g., 'model.pth').
        model_name (str): Nombre del modelo (por ejemplo, 'CSANetMedical').
        model_kwargs (dict): Argumentos necesarios para instanciar el modelo interno.
        loss_kwargs (dict): Argumentos necesarios para instanciar la función de pérdida (si se usó como nn.Module).
    """
    print(f"Cargando checkpoint desde: {checkpoint_path}")

    # Cargar el módulo de PyTorch Lightning desde el checkpoint
    # La clase LightningModelWrapper debe coincidir con la estructura del modelo entrenado
    lightning_model = LightningModelWrapper.load_from_checkpoint(
        checkpoint_path,
        model_name=model_name,
        model_kwargs=model_kwargs,
        loss_kwargs=loss_kwargs, # Pasar loss_kwargs si __init__ los requiere
        # Puedes necesitar pasar learning_rate u otros hparams si el constructor original los requiere
        learning_rate=1e-4, # Pasa un valor por defecto o el usado en entrenamiento si es necesario
        strict=True # Asegura que todas las claves del checkpoint coincidan con las del modelo cargado
    )

    # Extraer el modelo interno
    internal_model = lightning_model.model # Acceder al atributo 'model' del LightningModule

    # Poner el modelo en modo eval (importante para capas como Dropout, BatchNorm)
    internal_model.eval()

    print(f"Exportando modelo interno a: {output_model_path}")
    # Guardar solo el estado del modelo interno
    torch.save(internal_model.state_dict(), output_model_path)
    print("Modelo exportado exitosamente.")


@hydra.main(config_path="../config", config_name="config", version_base=None) # Asegúrate del path y nombre
def main(cfg: DictConfig):
    print("Configurando entorno...")
    set_seed(cfg.reproducibility.seed) # Usar cfg de Hydra

    # --- Configuración específica para exportación ---
    # Ruta del checkpoint a cargar (ajusta según tu estructura y el checkpoint específico)
    checkpoint_to_load = "/content/qwen/experiments/exp_CSANetMedical_test_run_1/checkpoints/epoch04-val_loss_val_loss_0.5723.ckpt" # Ajusta la ruta
    # Ruta donde se guardará el modelo interno
    output_model_file = "/content/qwen/models/csnet_medical_exported.pth" # Ajusta la ruta y nombre
    model_name = cfg.model.name # Usar cfg.model.name de la configuración

    # Argumentos para instanciar el modelo interno (debe coincidir con entrenamiento)
    model_kwargs = {
        'num_classes': cfg.dataset.num_classes, # Usar cfg
        'alpha': cfg.model.attention_alpha,    # Usar cfg
        'gamma': cfg.model.attention_gamma,    # Usar cfg
        # Añadir otros argumentos específicos de CSANetMedical si es necesario
    }
    # Argumentos para instanciar la función de pérdida (debe coincidir con entrenamiento)
    loss_kwargs = {
        'class_weights': cfg.dataset.class_weights, # Usar cfg
        'lambda_attention': cfg.loss.lambda_attention # Usar cfg
    }

    # Asegurar directorio de salida
    import os
    os.makedirs(os.path.dirname(output_model_file), exist_ok=True)

    print(f"Exportando modelo {model_name} desde checkpoint: {checkpoint_to_load}")
    export_model_from_checkpoint(
        checkpoint_path=checkpoint_to_load,
        output_model_path=output_model_file,
        model_name=model_name,
        model_kwargs=model_kwargs,
        loss_kwargs=loss_kwargs
    )
    print(f"El modelo exportado se ha guardado en: {output_model_file}")


if __name__ == "__main__":
    main()
