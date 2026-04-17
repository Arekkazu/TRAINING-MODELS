# src/evaluation/metrics.py

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

def calculate_accuracy(y_true, y_pred):
    """Calcula la accuracy global."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    return accuracy_score(y_true, y_pred)

def calculate_f1_score(y_true, y_pred, average='macro'):
    """Calcula el F1-score."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    return f1_score(y_true, y_pred, average=average)

def calculate_auc_roc(y_true, y_pred_proba, num_classes):
    """Calcula AUC-ROC macro."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_proba, torch.Tensor):
        y_pred_proba = y_pred_proba.cpu().numpy()

    # Si num_classes > 2, usar One-vs-Rest (ovr)
    if num_classes > 2:
        # Asegurar formato one-hot para y_true si es necesario
        if y_true.ndim == 1 or y_true.shape[1] != num_classes:
            # Convertir etiquetas enteras a one-hot
            y_true_one_hot = F.one_hot(torch.tensor(y_true), num_classes=num_classes).numpy() if isinstance(y_true, np.ndarray) else F.one_hot(torch.from_numpy(y_true), num_classes=num_classes).numpy()
        else:
            y_true_one_hot = y_true

        try:
            auc_macro = roc_auc_score(y_true_one_hot, y_pred_proba, average='macro', multi_class='ovr')
        except ValueError as e:
            # Si hay una sola clase en el batch o problemas de formato
            print(f"Error en calculate_auc_roc: {e}")
            auc_macro = float('nan')
    else:
        # Caso binario (ajusta si es necesario)
        try:
            auc_macro = roc_auc_score(y_true, y_pred_proba[:, 1]) # Suponiendo probabilidad de clase positiva
        except ValueError:
            auc_macro = float('nan')
    return auc_macro

def calculate_sensitivity_class_1(y_true, y_pred):
    """Calcula la sensibilidad para la Clase 1 (detección temprana crítica)."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape[0] <= 1 or 1 >= cm.shape[0]:
        # Si no hay predicciones para clase 1 o verdaderos positivos, o la clase 1 no existe en la matriz
        return float('nan')

    try:
        # Suponiendo que Clase 1 es índice 1
        # TP / (TP + FN)
        tp = cm[1, 1] if len(cm) > 1 else 0
        fn = cm[1, :].sum() - tp if len(cm) > 1 else 0
        if (tp + fn) == 0:
            return float('nan')
        return tp / (tp + fn)
    except IndexError:
        # Si la clase 1 no existe en la predicción o verdad
        return float('nan')

def dice_coefficient(pred, target, smooth=1e-5):
    """
    Calcula el coeficiente Dice para alineación atención-anatomía.
    pred: [B, 1, H, W] o [B, H, W] - Mapa de atención
    target: [B, 1, H, W] o [B, H, W] - Mapa anatómico
    """
    if isinstance(pred, torch.Tensor):
        pred_flat = pred.contiguous().view(-1).float()
    else:
        pred_flat = torch.tensor(pred).contiguous().view(-1).float()

    if isinstance(target, torch.Tensor):
        target_flat = target.contiguous().view(-1).float()
    else:
        target_flat = torch.tensor(target).contiguous().view(-1).float()

    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()

    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.item()

def iou_score(pred, target, smooth=1e-5):
    """
    Calcula IoU (Intersección sobre Unión) para alineación atención-anatomía.
    pred: [B, 1, H, W] o [B, H, W] - Mapa de atención
    target: [B, 1, H, W] o [B, H, W] - Mapa anatómico
    """
    if isinstance(pred, torch.Tensor):
        pred_flat = pred.contiguous().view(-1).float()
    else:
        pred_flat = torch.tensor(pred).contiguous().view(-1).float()

    if isinstance(target, torch.Tensor):
        target_flat = target.contiguous().view(-1).float()
    else:
        target_flat = torch.tensor(target).contiguous().view(-1).float()

    intersection = (pred_flat * target_flat).sum()
    union = (pred_flat + target_flat - pred_flat * target_flat).sum()

    iou = (intersection + smooth) / (union + smooth)
    return iou.item()

def calculate_attention_alignment_metrics(attention_maps, anatomical_priors):
    """
    Calcula métricas de alineación entre mapas de atención y mapas anatómicos.
    attention_maps: Dict de {nombre_punto: tensor_mapa_atención}
    anatomical_priors: Tensor [B, 1, H, W] (ya debe estar en el tamaño correcto para comparar con att_maps)
    """
    dice_scores = []
    iou_scores = []

    if not attention_maps or anatomical_priors is None:
        return float('nan'), float('nan')

    for att_map in attention_maps.values():
        # att_map: [B, C_att, H_att, W_att] (p. ej., [16, 96, 45, 64])
        # anatomical_priors: [B, 1, H_prior, W_prior] (p. ej., [16, 1, 1024, 708])

        # Redimensionar prior anatómico para que coincida con la resolución del mapa de atención
        # Usamos bilinear para mantener valores en el rango [0, 1]
        resized_prior = F.interpolate(
            anatomical_priors, # [B, 1, H_prior, W_prior]
            size=att_map.shape[2:], # [H_att, W_att]
            mode='bilinear',
            align_corners=False
        ) # [B, 1, H_att, W_att]

        # Binarizar mapas para métricas de alineación (threshold 0.5)
        # Promediar canales de att_map si tiene más de 1 (p. ej., [B, 96, H, W] -> [B, 1, H, W])
        # o tomar un canal específico si es [B, 1, H, W]
        if att_map.shape[1] > 1:
            att_map_spatial = torch.mean(att_map, dim=1, keepdim=True) # [B, 1, H, W]
        else:
            att_map_spatial = att_map # [B, 1, H, W]

        att_binary = (att_map_spatial > 0.5).float() # [B, 1, H, W]
        prior_binary = (resized_prior > 0.5).float() # [B, 1, H, W]

        dice = dice_coefficient(att_binary, prior_binary)
        iou = iou_score(att_binary, prior_binary)

        dice_scores.append(dice)
        iou_scores.append(iou)

    # Promediar sobre todos los puntos de inserción (y potencialmente batches si se acumulan aquí)
    mean_dice = np.mean(dice_scores) if dice_scores else float('nan')
    mean_iou = np.mean(iou_scores) if iou_scores else float('nan')

    return mean_dice, mean_iou

# Tests estadísticos (implementación simplificada)
def delong_test(y_true, y_pred_proba_1, y_pred_proba_2, num_classes):
    """Test DeLong para comparar AUCs (simplificado)."""
    # Implementación real requiere cálculos complejos de U-statistics
    # Usamos una aproximación basada en la diferencia de AUCs y su varianza
    auc1 = calculate_auc_roc(y_true, y_pred_proba_1, num_classes)
    auc2 = calculate_auc_roc(y_true, y_pred_proba_2, num_classes)

    if np.isnan(auc1) or np.isnan(auc2):
        return float('nan'), float('nan')

    # Aproximación simple: calcular la diferencia y una p-valor asintótico
    diff_auc = auc1 - auc2
    print(f"Test DeLong simplificado: Diferencia AUC = {diff_auc:.4f}")
    return diff_auc, float('nan') # p_valor aproximado no implementado aquí

def mcnemar_test(y_true, y_pred_1, y_pred_2):
    """Test McNemar para comparar clasificaciones binarias (simplificado para multiclase)."""
    # Para multiclase, McNemar se aplica a pares de clases o se binariza
    # Simplificamos: comparamos exactitud de predicciones
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_1, torch.Tensor):
        y_pred_1 = y_pred_1.cpu().numpy()
    if isinstance(y_pred_2, torch.Tensor):
        y_pred_2 = y_pred_2.cpu().numpy()

    correct_1 = (y_true == y_pred_1).astype(int)
    correct_2 = (y_true == y_pred_2).astype(int)

    # Tabla de contingencia simplificada: ambos correctos, ambos incorrectos, etc.
    # b = uno correcto, otro incorrecto (1->0) -> pred_1 correcta, pred_2 incorrecta
    # c = uno correcto, otro incorrecto (0->1) -> pred_1 incorrecta, pred_2 correcta
    b = (correct_1 * (1 - correct_2)).sum() # pred_1 correcta, pred_2 incorrecta
    c = ((1 - correct_1) * correct_2).sum() # pred_1 incorrecta, pred_2 correcta

    if (b + c) == 0:
        print("Test McNemar: No hay diferencias entre modelos en este batch.")
        return float('nan'), 1.0 # p_valor = 1.0 si no hay diferencias

    chi2 = (abs(b - c) - 1)**2 / (b + c)
    p_value = 1 - torch.distributions.chi2.Chi2(df=1).cdf(torch.tensor(chi2)).item() # Aproximación con PyTorch

    return chi2, p_value

def bootstrap_confidence_interval(metric_func, y_true, y_pred_or_proba, n_bootstrap=1000, alpha=0.05):
    """
    Calcula intervalos de confianza bootstrap para una métrica.
    metric_func: función que toma (y_true, y_pred_or_proba) y devuelve un valor escalar
    """
    metrics = []
    n_samples = len(y_true) if isinstance(y_true, np.ndarray) else y_true.shape[0]

    for _ in range(n_bootstrap):
        # Muestreo con reemplazo
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices] if isinstance(y_true, np.ndarray) else y_true[indices]
        if isinstance(y_pred_or_proba, tuple):
            # Si es una tupla, asumimos (y_pred, y_pred_proba)
            y_pred_boot = y_pred_or_proba[0][indices] if isinstance(y_pred_or_proba[0], np.ndarray) else y_pred_or_proba[0][indices]
            y_pred_proba_boot = y_pred_or_proba[1][indices] if isinstance(y_pred_or_proba[1], np.ndarray) else y_pred_or_proba[1][indices]
            metric_val = metric_func(y_true_boot, (y_pred_boot, y_pred_proba_boot))
        else:
            y_pred_boot_or_proba = y_pred_or_proba[indices] if isinstance(y_pred_or_proba, np.ndarray) else y_pred_or_proba[indices]
            metric_val = metric_func(y_true_boot, y_pred_boot_or_proba)

        metrics.append(metric_val)

    # Calcular percentiles
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    ci_lower = np.percentile(metrics, lower_percentile)
    ci_upper = np.percentile(metrics, upper_percentile)

    return ci_lower, ci_upper
