# CSANet Medical - Sistema de Clasificación de Imágenes Retinianas

## Descripción General

CSANet (Convolutional Self-Attention Network) es un sistema de aprendizaje profundo diseñado para la clasificación de imágenes médicas de retina, específicamente enfocado en el diagnóstico de enfermedades oculares. El modelo incorpora módulos de atención anatómica que permiten enfocar el procesamiento en regiones anatómicamente relevantes de la retina.

## Arquitectura del Modelo

### CSANetMedical

El modelo principal está basado en **EfficientNet-B3** con los siguientes componentes clave:

- **Backbone**: EfficientNet-B3 preentrenado en ImageNet
- **Módulos de Atención Anatómica**: Insertados en puntos estratégicos de la red (índices 4, 9, 14)
- **Mecanismo de Atención**: Combinación de atención espacial y por canal con priorización anatómica
- **Fórmula de Atención**: `A = γ × (α × Aₛ + (1-α) × A꜀) ⊙ P + (1-γ) × 1`

### Componentes Principales

1. **AnatomicalAttentionModule**
   - Atención espacial con convoluciones depthwise
   - Atención por canal con pooling global
   - Fusión ponderada con parámetros α y γ
   - Incorporación de prior anatómica P

2. **TotalLoss Function**
   - Pérdida de clasificación (CrossEntropy)
   - Pérdida de atención (Dice Loss)
   - Combinación: `L_total = L_cls + λ_att * L_att`

## Configuración del Entrenamiento

### Estructura de Configuración

El sistema utiliza Hydra para gestión de configuración con tres archivos principales:

- `config/config.yaml`: Configuración principal
- `config/dataset.yaml`: Configuración del dataset
- `config/training.yaml`: Hiperparámetros de entrenamiento

### Parámetros Principales

#### Dataset
```yaml
image_size: [1024, 708]  # Mantener proporción original
num_classes: 5
class_weights: [1.0, 2.0, 1.5, 1.2, 1.0]  # Pesos para clases desbalanceadas
```

#### Entrenamiento
```yaml
batch_size: 16
num_epochs: 100
learning_rate: 1e-4
optimizer: "adamw"
weight_decay: 1e-4
scheduler: "cosine_annealing"
mixed_precision: True  # Entrenamiento con FP16
```

#### Modelo
```yaml
attention_alpha: 0.5  # Balance entre atención espacial y por canal
attention_gamma: 0.8  # Influencia del prior anatómico
lambda_attention: 0.1  # Peso de la pérdida de atención
```

## Estructura del Proyecto

```
qwen/
├── config/                    # Configuración Hydra
│   ├── config.yaml
│   ├── dataset.yaml
│   └── training.yaml
├── src/
│   ├── models/
│   │   ├── architectures/     # Implementaciones de modelos
│   │   ├── attention/         # Módulos de atención
│   │   └── factory.py         # Fábrica de modelos
│   ├── training/
│   │   └── loss_functions.py  # Funciones de pérdida
│   ├── data/
│   │   └── dataloaders.py     # Carga y preprocesamiento
│   ├── anatomical_maps/       # Generación de priors anatómicos
│   └── utils/                 # Utilidades
├── scripts/
│   └── train_model.py         # Script principal de entrenamiento
└── experiments/               # Salidas de entrenamiento
```

## Proceso de Entrenamiento

### 1. Preparación de Datos

- **Estructura del Dataset**:
  ```
  DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/
  ├── train/
  │   ├── 0/  # Clase 0
  │   ├── 1/  # Clase 1
  │   └── .../
  ├── val/
  └── test/
  ```

- **Data Augmentation**:
  ### Determinación de Ruidos

  Los parámetros de ruido y transformación se determinaron basándose en las mejores prácticas para imágenes médicas retinianas:

  #### **Parámetros de Ruido Visual (Fase 2)**
  - **Brillo (brightness_limit: 0.2)**: Variación del 20% para simular diferencias de iluminación
  - **Contraste (contrast_limit: 0.2)**: Ajuste del 20% para variaciones de contraste natural
  - **Saturación (saturation_limit: 0.2)**: Cambio del 20% en intensidad de color
  - **Tono (hue_limit: 0.1)**: Variación limitada del 10% para preservar colores médicos

  #### **Transformaciones Geométricas**
  - **Volteo Horizontal (prob: 0.5)**: Alta probabilidad ya que la simetría bilateral es común
  - **Volteo Vertical (prob: 0.2)**: Baja probabilidad para mantener orientación anatómica
  - **Rotación (limit: 10°)**: Rotación limitada para preservar estructura anatómica
  - **Shift-Scale-Rotate (prob: 0.5)**: Combinación de transformaciones afines

  #### **Ruido Estructural**
  - **Desenfoque (blur_limit: 3, prob: 0.1)**: Desenfoque leve para simular imágenes fuera de foco
  - **CLAHE (prob: 0.1)**: Mejora de contraste adaptativo para variaciones de calidad
  - **Transformación Elástica (prob: 0.1)**: Deformaciones no lineales para robustez

  #### **Justificación de Valores**
  Los límites se eligieron conservadoramente para:
  - Preservar características anatómicas críticas
  - Simular variaciones realistas en adquisición de imágenes
  - Evitar transformaciones que alteren diagnósticos
  - Mantener la integridad de landmarks anatómicos

  #### **Determinación de Pesos de Clase**
  Los pesos de clase se calcularon para manejar desbalance en el dataset:

  - **Clase 0**: Peso 1.0 - Clase mayoritaria o balanceada
  - **Clase 1**: Peso 2.0 - Clase más desbalanceada (frecuencia ~50% menor)
  - **Clase 2**: Peso 1.5 - Clase moderadamente desbalanceada
  - **Clase 3**: Peso 1.2 - Clase ligeramente desbalanceada
  - **Clase 4**: Peso 1.0 - Clase balanceada

  **Método de cálculo**:
  - Pesos inversamente proporcionales a la frecuencia de cada clase
  - Normalizados para mantener estabilidad numérica
  - Basados en análisis de distribución del dataset de entrenamiento

  **Objetivo**:
  - Prevenir sesgo hacia clases mayoritarias
  - Mejorar sensibilidad en clases minoritarias
  - Mantener estabilidad del entrenamiento

### 2. Generación de Priors Anatómicos

El sistema genera mapas de priorización anatómica que incluyen:

- **Mácula**: Región central con sigma=80 (área de alta sensibilidad visual)
- **Disco Óptico**: Desplazado a la derecha con sigma=60 (punto de entrada del nervio óptico)
- **Patrón Vascular**: Patrón radial desde el disco óptico (estructura vascular principal)

Los valores de sigma se determinaron basándose en:
- **Sigma=80 para mácula**: Cobertura del área macular central (≈6mm diámetro)
- **Sigma=60 para disco óptico**: Tamaño típico del disco óptico (≈1.5mm diámetro)
- **Localización anatómica**: Posiciones relativas basadas en anatomía retiniana estándar

### 3. Pipeline de Entrenamiento

1. **Inicialización**: Carga de configuración y preparación de dataloaders
2. **Forward Pass**:
   - Procesamiento a través de EfficientNet-B3
   - Aplicación de módulos de atención en puntos estratégicos
   - Incorporación de prior anatómico
3. **Cálculo de Pérdida**:
   - Pérdida de clasificación (CrossEntropy)
   - Pérdida de atención (Dice Loss vs prior anatómico)
4. **Backward Pass**: Optimización con AdamW
5. **Validación**: Evaluación en conjunto de validación
6. **Checkpointing**: Guardado automático de mejores modelos

### 4. Características Avanzadas

- **Early Stopping**: Detención automática tras 10 épocas sin mejora (patience=10)
- **Mixed Precision**: Entrenamiento con FP16 para mayor velocidad y uso de memoria
- **Gradient Clipping**: Limitación de gradientes a 1.0 para estabilidad
- **Reproducibilidad**: Semilla fija (42) y modo determinístico
- **TensorBoard Logging**: Seguimiento de métricas en tiempo real

#### **Parámetros de Ruido en el Modelo**
- **α (attention_alpha: 0.5)**: Balance igual entre atención espacial y por canal
- **γ (attention_gamma: 0.8)**: Alta influencia del prior anatómico (80%)
- **λ_att (lambda_attention: 0.1)**: Peso moderado para pérdida de atención vs clasificación

Estos valores se optimizaron para:
- **α=0.5**: Equilibrio entre información espacial y características de canal
- **γ=0.8**: Fuerte guía anatómica manteniendo flexibilidad del modelo
- **λ_att=0.1**: Balance entre aprendizaje supervisado y regularización anatómica

#### **Determinación de Puntos de Inserción de Atención**

Los módulos de atención se insertan en puntos estratégicos de la arquitectura:

**CSANetMedical (EfficientNet-B3)**:
- **Índice 4**: Después de mbconv1 (~48 canales) - características de bajo nivel
- **Índice 9**: Después de mbconv3 (~144 canales) - características intermedias
- **Índice 14**: Después de mbconv5 (~384 canales) - características de alto nivel

**CSANetLarge (EfficientNet-B5)**:
- **Índice 4**: ~48 canales (bajo nivel)
- **Índice 9**: ~80 canales (intermedio)
- **Índice 16**: ~176 canales (alto nivel)

**CSANetSmall (EfficientNet-B0)**:
- **Índice 2**: ~24 canales (bajo nivel)
- **Índice 4**: ~48 canales (intermedio)
- **Índice 6**: ~96 canales (alto nivel)

**Justificación de la Selección**:
- **Distribución multi-escala**: Cobertura de características en diferentes resoluciones
- **Progresión lógica**: Bajo → Medio → Alto nivel de abstracción
- **Capacidad computacional**: Equilibrio entre efectividad y sobrecarga
- **Arquitectura backbone**: Adaptación a la estructura específica de EfficientNet

## Ejecución

### Entrenamiento
```bash
cd qwen
python scripts/train_model.py
```

### Configuración Personalizada
```bash
python scripts/train_model.py training.batch_size=32 training.learning_rate=2e-4
```

## Salidas del Entrenamiento

Cada experimento genera:

- **Checkpoints**: Modelos guardados automáticamente
- **TensorBoard Logs**: Métricas de entrenamiento/validación
- **Configuración**: Copia de la configuración utilizada

Estructura de salida:
```
experiments/
└── exp_CSANetMedical_test_run_1/
    ├── checkpoints/
    │   ├── epoch=04-val_loss=0.5723.ckpt
    │   └── last.ckpt
    └── tb_logs/
        └── version_0/
```

## Módulos de Atención

### Localización
Los módulos de atención se insertan en los siguientes puntos de EfficientNet-B3:
- **Índice 4**: Después de mbconv1 (~48 canales)
- **Índice 9**: Después de mbconv3 (~144 canales)
- **Índice 14**: Después de mbconv5 (~384 canales)

### Funcionamiento
1. **Atención Espacial**: Convoluciones depthwise para capturar relaciones espaciales
2. **Atención por Canal**: Pooling global y capas fully-connected
3. **Fusión**: Combinación ponderada con parámetro α
4. **Priorización**: Multiplicación por mapa anatómico con parámetro γ

## Optimizaciones

### Técnicas Implementadas
- **Weight Decay**: Regularización L2 de 1e-4
- **Cosine Annealing**: Programación de learning rate
- **Class Weights**: Compensación de desbalance de clases
- **Gradient Clipping**: Prevención de exploding gradients

### Configuración de Hardware
```yaml
device: "cuda"
num_workers: 4
pin_memory: True
mixed_precision: True
```

## Dependencias Principales

### Python Packages
- PyTorch 2.0+
- PyTorch Lightning
- Hydra (gestión de configuración)
- TorchVision
- TensorBoard
- Albumentations (data augmentation)
- OpenCV-Python
- Scikit-learn
- SciPy
- Pandas
- Matplotlib
- Seaborn

### Conda Environment
El proyecto incluye un archivo `environment.yml` para crear un entorno conda completo:

```bash
conda env create -f environment.yml
conda activate retina-diagnosis-fase4
```

### Dependencias Opcionales
- Pydot y Graphviz (para visualización de modelos)
- TQDM (para barras de progreso)

## Referencias

El diseño del sistema está basado en:
- Arquitecturas EfficientNet para visión computacional
- Mecanismos de atención para procesamiento médico
- Técnicas de data augmentation específicas para imágenes médicas
- Métodos de regularización y optimización modernos
