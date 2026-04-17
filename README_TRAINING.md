# Training (mínimo y al grano)

Este repo está pensado para **entrenar/ajustar** el modelo en local sin subir artefactos pesados (datasets, checkpoints, outputs).  
Tu código y configs viven en `src/`, `scripts/` y los `config*.yaml`.

Docs clave:
- Optimización Bayesiana: `BAYESIAN_OPT.md`

## 0) Requisitos
- Python 3.x
- (Recomendado) GPU + CUDA si vas a entrenar rápido
- Dependencias:
  - `requirements.txt` **o** `environment.yml`

## 1) Setup rápido (elige 1)
### Opción A: pip
```/dev/null/sh#L1-3
pip install -r requirements.txt
```

### Opción B: conda
```/dev/null/sh#L1-4
conda env create -f environment.yml
conda activate <TU_ENV>
```

## 2) Dataset (local, NO se sube)
Coloca tu dataset donde quieras en tu PC (fuera o dentro del repo; idealmente fuera).

Si tu dataset está “sin splits”, puedes generarlos con:
```/dev/null/sh#L1-2
python split_dataset.py --root_dir /ruta/a/tu_dataset
```

Luego edita **un config** para apuntar a tus rutas de dataset:
- `config_safe_fixed.yaml` (recomendado para empezar)
- `config_safe.yaml`
- `config_custom.yaml`
- `config_camcl.yaml`

Busca campos tipo `train_dir`, `val_dir`, `test_dir`, `output_dir` y pon tus rutas.

## 3) Entrenar (elige el modo)

### A) Entrenamiento principal (recomendado): Hydra + `scripts/train_model.py`
Este es el flujo más “limpio” para ajustar hiperparámetros sin tocar el código:
```/dev/null/sh#L1-2
python scripts/train_model.py model.name=AGCNNMedical experiment_suffix=local_run
```

Ejemplo “safe” por overrides (equivalente a lo que hace el launcher):
```/dev/null/sh#L1-12
python scripts/train_model.py \
  model.name=AGCNNMedical \
  model.attention_alpha=0.3 \
  model.attention_gamma=0.5 \
  training.batch_size=8 \
  training.learning_rate=1e-5 \
  training.num_epochs=100 \
  training.mixed_precision=false \
  training.gradient_clipping=0.5 \
  loss.lambda_attention=0.05 \
  hardware.num_workers=2 \
  experiment_suffix=safe_fixed
```

### B) CAMCL desde config (pipeline dedicado)
```/dev/null/sh#L1-2
python train_camcl_from_config.py --config config_camcl.yaml
```
> Si el script no acepta `--config`, abre el archivo y revisa los argumentos esperados (suele estar en `argparse`).

### C) Offline launcher (si entrenas sin internet / con cache local)
```/dev/null/sh#L1-2
python train_offline_ready.py
```
o
```/dev/null/sh#L1-2
python train_offline_launcher.py --model AGCNNMedical
```

### D) Bayesian Optimization (Optuna)
Lee `BAYESIAN_OPT.md` y ejecuta:
```/dev/null/sh#L1-2
python optimize_hyperparams.py --model CSANetMedical
```

## 4) Salidas: dónde mirar
En general, los artefactos caen en:
- `outputs/`
- `experiments/`
- `CHECKPOINTS/` (o variantes)
- logs en consola / archivos dentro de esas carpetas

Si quieres reanudar entrenamiento, normalmente se hace pasando un `--resume` o `--checkpoint` (depende del script).

---

# .gitignore (recomendado)
El repo ya incluye `.gitignore`. La idea es **subir código y configs**, pero mantener local:
- dataset (imágenes)
- outputs/experiments/logs
- checkpoints/weights/export
- caches (pretrained, wandb, etc.)

## Qué debe quedar versionado (lo justo y necesario)
- `src/` (código)
- `scripts/` (entrenamiento principal)
- `config/` y `config_*.yaml` (configs)
- `requirements.txt` y/o `environment.yml`
- `README.md` + este `README_TRAINING.md` + `BAYESIAN_OPT.md`
- utilidades: `split_dataset.py`, `optimize_hyperparams.py`