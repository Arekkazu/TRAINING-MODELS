# Bayesian Optimization — Guía de uso

## Requisito

```bash
pip install optuna
```

---

## Uso básico

```bash
python optimize_hyperparams.py --model CSANetMedical
python optimize_hyperparams.py --model MARRNetMedical
```

Al terminar genera automáticamente:
```
experiments/optuna/best_csanetmedical.yaml
experiments/optuna/best_marrnetmedical.yaml
```

---

## Parámetros del script

| Flag | Default | Qué controla |
|---|---|---|
| `--trials` | 30 | Cuántas combinaciones de hiperparámetros probar |
| `--epochs` | 10 | Épocas de entrenamiento por cada combinación |
| `--limit-train-batches` | 50 | Batches por época (limita para que sea rápido) |
| `--limit-val-batches` | 20 | Batches de validación por trial |
| `--storage` | None | Archivo SQLite para reanudar si se interrumpe |
| `--output-dir` | experiments/optuna | Dónde guardar el YAML final |

---

## Flujo completo

```
1. python optimize_hyperparams.py --model CSANetMedical
         ↓  30 trials × 10 épocas (batches limitados)
         ↓  trials malos se cancelan automáticamente
         ↓  genera best_csanetmedical.yaml

2. python <tu_script_de_entrenamiento>.py --config experiments/optuna/best_csanetmedical.yaml
         ↓  entrenamiento completo (100 épocas) con los mejores hiperparámetros
```

---

## Cómo ajustar para mejores resultados

### Trials (`--trials`)
- **Mínimo recomendado: 30** — por debajo Optuna no aprende bien el espacio
- Con 50+ trials la búsqueda se vuelve más precisa pero tarda el doble
- Los primeros 5 trials son siempre exploratorios (aleatorios)

### Épocas por trial (`--epochs`)
- Muy pocas (< 7): el modelo no converge suficiente, la señal es ruidosa
- Muy muchas (> 20): cada trial tarda mucho, 30 trials se vuelve inviable
- **Recomendado: 10–15** — suficiente para ver si una combinación es prometedora

### Batches limitados (`--limit-train-batches`)
- Controla cuántas imágenes ve el modelo por época durante la búsqueda
- Con `batch_size=4` y `limit=50` → 200 imágenes por época
- **Si hay pocas imágenes en el dataset**: subir a 80–100
- **Si el dataset es grande**: 50 es suficiente

### Si muchos trials salen con `val_loss = inf`
Significa NaN en los gradientes. Bajar el rango de `learning_rate` en `SEARCH_SPACE`:
```python
"learning_rate": ("log_float", 1e-6, 5e-5),  # antes era 1e-4
```

### Si todos los trials dan un val_loss muy similar (sin mejora)
El espacio de búsqueda es muy estrecho. Ampliar rangos en `SEARCH_SPACE` (al inicio del script).

---

## Reanudar si se interrumpe

```bash
# Primera ejecución
python optimize_hyperparams.py --model CSANetMedical --storage sqlite:///optuna.db

# Si Ctrl+C o se cae — continúa desde donde quedó
python optimize_hyperparams.py --model CSANetMedical --storage sqlite:///optuna.db --trials 30
```

Los trials ya completados no se repiten.

---

## Qué optimiza internamente

| Hiperparámetro | Rango |
|---|---|
| `learning_rate` | 1e-6 → 1e-4 (escala log) |
| `weight_decay` | 1e-7 → 1e-5 (escala log) |
| `alpha` (atención espacial/canal) | 0.1 → 0.8 |
| `gamma` (peso del prior anatómico) | 0.3 → 0.95 |
| `lambda_attention` (peso de la loss de atención) | 0.01 → 0.15 |
| `gradient_clipping` | 0.1 → 2.0 |
