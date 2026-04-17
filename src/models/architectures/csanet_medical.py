# src/models/architectures/csanet_medical.py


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


import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3

from ...utils.reproducibility import set_seed
from ..attention.anatomical_attention import AnatomicalAttentionModule


class CSANetMedical(nn.Module):
    """
    CSANetMedical - Convolutional Self-Attention Network con atención anatómica
    Basado en EfficientNet-B3 con módulos de atención en puntos estratégicos
    """

    def __init__(self, num_classes=5, attention_points=None, alpha=0.5, gamma=0.8):
        super().__init__()
        set_seed(42)  # Garantizar reproducibilidad

        # Configurar puntos de inserción de atención por defecto
        if attention_points is None:
            # Puntos de inserción según el pseudocódigo de la Fase 3 y análisis previo
            # Usaremos índices aproximados de features de EfficientNet-B3
            # El error de tipos anterior sugiere que la asignación fija era incorrecta.
            # Vamos a definir los índices y luego inferiremos canales dinámicamente
            # durante la inicialización en __init__.
            self.attention_indices = [4, 9, 14]  # Mantenemos los índices propuestos
        else:
            self.attention_indices = attention_points

        # Cargar EfficientNet-B3 preentrenado temporalmente para inferir canales
        # y luego quedarnos solo con la parte de features
        weights = EfficientNet_B3_Weights.DEFAULT
        backbone_full = efficientnet_b3(weights=weights)
        backbone_features = backbone_full.features  # nn.Sequential

        # Congelar batch norm si es necesario para estabilidad
        for module in backbone_features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        # --- INICIALIZACIÓN DINÁMICA DE SUBMÓDULOS ---
        # Iteramos sobre los bloques de features para reconstruir la arquitectura
        # y crear los módulos de atención con el número correcto de canales
        self.features = nn.Sequential()  # Módulo vacío para ir agregando bloques
        self.attention_modules = nn.ModuleDict()  # Diccionario para módulos de atención

        for i, block in enumerate(backbone_features):
            # Agregar el bloque actual a nuestra nueva secuencia
            self.features.add_module(f"block_{i}", block)

            # Si este índice es un punto de inserción
            if i in self.attention_indices:
                # Inferir canales de salida del bloque *antes* de agregar la atención
                # Para hacerlo, necesitamos un tensor temporal para inferir la salida
                # del bloque actual *antes* de que se procese el siguiente bloque.
                # Una forma más directa es usar la arquitectura de EfficientNet-B3
                # y mapear los índices a canales esperados, pero como puede ser complejo
                # y propenso a errores, la mejor forma es usar el modelo ya cargado
                # y consultar los canales de entrada de la capa convolucional siguiente
                # o la salida del bloque actual.
                # Sin embargo, para una inferencia precisa *durante* __init__,
                # lo más fiable es conocer los canales de antemano o usar un hook.
                # Dado que EfficientNet-B3 es estándar, podemos mapear manualmente
                # los índices de features a canales aproximados (aunque no exactos
                # para bloques compuestos).
                # Revisamos la arquitectura de EfficientNet-B3 para obtener canales
                # de salida aproximados en los índices 4, 9, 14 de features.
                # features[4]:  out_channels ~ 48 (después de mbconv1)
                # features[9]:  out_channels ~ 144 (después de mbconv3)
                # features[14]: out_channels ~ 384 (después de mbconv5)
                # ESTE MAPEO PUEDE SER INCORRECTO. La forma correcta es inferirlo.
                # Usaremos un enfoque más robusto: Inferir canales durante __init__
                # usando un tensor temporal y el modelo completo cargado.
                # Creamos un modelo temporal para inferir canales.
                temp_model = nn.Sequential()
                for j in range(i + 1):  # Agregar bloques hasta el índice actual
                    temp_model.add_module(f"temp_block_{j}", backbone_features[j])

                # Pase forward temporal con un tensor pequeño
                dummy_input = torch.randn(1, 3, 1024, 708)  # Tamaño de entrada estándar
                temp_output = temp_model(dummy_input)
                in_channels = temp_output.shape[1]  # Canales de salida del bloque i

                print(
                    f"Inicializando módulo de atención para índice {i} con {in_channels} canales."
                )

                # Crear y registrar el módulo de atención
                attention_module = AnatomicalAttentionModule(
                    in_channels=in_channels, alpha=alpha, gamma=gamma
                )
                # Agregarlo al módulo de atención para que PyTorch lo registre
                self.attention_modules[f"attention_module_{i}"] = attention_module

        # Cabeza de clasificación modificada
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(1536, 512),  # 1536 es el tamaño de salida de EfficientNet-B3
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, anatomical_prior=None):
        # Almacenar mapas de atención para visualización y pérdida
        attention_maps = {}

        # Forward pass a través de los bloques de features
        for i, block in enumerate(self.features):
            x = block(x)

            # Aplicar atención en los índices definidos
            attention_key = f"attention_module_{i}"
            if i in self.attention_indices and anatomical_prior is not None:
                # Aplicar el módulo de atención ya inicializado
                x, att_map = self.attention_modules[attention_key](x, anatomical_prior)
                attention_maps[str(i)] = att_map

        # Clasificación final
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        return logits, attention_maps
