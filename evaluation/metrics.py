import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def calculate_accuracy(y_true, y_pred):
    """Calcula la accuracy global."""
    return accuracy_score(y_true.cpu().numpy(), y_pred.cpu().numpy())


def calculate_f1_score(y_true, y_pred, average="macro"):
    """Calcula el F1-score."""
    return f1_score(y_true.cpu().numpy(), y_pred.cpu().numpy(), average=average)


def calculate_auc_roc(y_true, y_pred_proba, num_classes):
    """Calcula AUC-ROC macro."""
    y_true_one_hot = F.one_hot(y_true, num_classes=num_classes).cpu().numpy()
    y_pred_proba_np = y_pred_proba.cpu().numpy()
    try:
        auc_macro = roc_auc_score(
            y_true_one_hot, y_pred_proba_np, average="macro", multi_class="ovr"
        )
    except ValueError:
        # Si hay una sola clase en el batch, devolver NaN
        auc_macro = float("nan")
    return auc_macro


def calculate_sensitivity_class_1(y_true, y_pred):
    """Calcula la sensibilidad para la Clase 1 (detección temprana crítica)."""
    cm = confusion_matrix(y_true.cpu().numpy(), y_pred.cpu().numpy())
    if cm.shape[0] <= 1:
        # Si no hay predicciones para clase 1 o verdaderos positivos
        return float("nan")
    try:
        # Suponiendo que Clase 1 es índice 1
        # TP / (TP + FN)
        tp = cm[1, 1] if len(cm) > 1 else 0
        fn = cm[1, :].sum() - tp if len(cm) > 1 else 0
        if (tp + fn) == 0:
            return float("nan")
        return tp / (tp + fn)
    except IndexError:
        # Si la clase 1 no existe en la predicción o verdad
        return float("nan")


def dice_coefficient(pred, target, smooth=1e-5):
    """
    Calcula el coeficiente Dice para alineación atención-anatomía.
    pred: [B, 1, H, W] o [B, H, W] - Mapa de atención
    target: [B, 1, H, W] o [B, H, W] - Mapa anatómico
    """
    pred_flat = pred.contiguous().view(-1).float()
    target_flat = target.contiguous().view(-1).float()

    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.item()


def iou_score(pred, target, smooth=1e-5):
    """
    Calcula IoU (Intersección sobre Unión) para alineación atención-anatomía.
    pred: [B, 1, H, W] o [B, H, W] - Mapa de atención
    target: [B, 1, H, W] o [B, H, W] - Mapa anatómico
    """
    pred_flat = pred.contiguous().view(-1).float()
    target_flat = target.contiguous().view(-1).float()

    intersection = (pred_flat * target_flat).sum()
    union = (pred_flat + target_flat - pred_flat * target_flat).sum()

    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def calculate_attention_alignment_metrics(attention_maps, anatomical_priors):
    """
    Calcula métricas de alineación entre mapas de atención y mapas anatómicos.
    attention_maps: Dict de {nombre_punto: tensor_mapa_atención}
    anatomical_priors: Tensor [B, 1, H, W]
    """
    dice_scores = []
    iou_scores = []

    if not attention_maps or anatomical_priors is None:
        return float("nan"), float("nan")

    for att_map in attention_maps.values():
        # Redimensionar prior al tamaño del mapa de atención
        resized_prior = F.interpolate(
            anatomical_priors,
            size=att_map.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        # Binarizar mapas para métricas de alineación (threshold 0.5)
        att_binary = (att_map > 0.5).float()
        prior_binary = (resized_prior > 0.5).float()

        dice = dice_coefficient(att_binary, prior_binary)
        iou = iou_score(att_binary, prior_binary)

        dice_scores.append(dice)
        iou_scores.append(iou)

    # Promediar sobre todos los puntos de inserción
    mean_dice = np.mean(dice_scores) if dice_scores else float("nan")
    mean_iou = np.mean(iou_scores) if iou_scores else float("nan")

    return mean_dice, mean_iou


# Tests estadísticos (implementación simplificada)
def delong_test(y_true, y_pred_proba_1, y_pred_proba_2, num_classes):
    """Test DeLong para comparar AUCs (simplificado)."""
    # Implementación real requiere cálculos complejos de U-statistics
    # Usamos una aproximación basada en la diferencia de AUCs y su varianza
    auc1 = calculate_auc_roc(y_true, y_pred_proba_1, num_classes)
    auc2 = calculate_auc_roc(y_true, y_pred_proba_2, num_classes)

    if np.isnan(auc1) or np.isnan(auc2):
        return float("nan"), float("nan")

    # Aproximación simple: calcular la diferencia y una p-valor asintótico
    # (Esta es una simplificación. La implementación real es más compleja)
    diff_auc = auc1 - auc2
    # Varianza aproximada (asumiendo independencia y tamaño de muestra grande)
    # Var(AUC) ~ (SE(AUC))^2, donde SE se estima de la curva ROC
    # No implementamos la estimación completa aquí
    # Se puede usar la librería `scikit_posthocs` o `delong_auc` para la versión completa
    # Por ahora, devolvemos la diferencia como métrica de comparación
    print(f"Test DeLong simplificado: Diferencia AUC = {diff_auc:.4f}")
    return diff_auc, float("nan")  # p_valor aproximado no implementado aquí


def mcnemar_test(y_true, y_pred_1, y_pred_2):
    """Test McNemar para comparar clasificaciones binarias (simplificado para multiclase)."""
    # Para multiclase, McNemar se aplica a pares de clases o se binariza
    # Simplificamos: comparamos exactitud de predicciones
    correct_1 = (y_true == y_pred_1).float()
    correct_2 = (y_true == y_pred_2).float()

    # Tabla de contingencia simplificada: ambos correctos, ambos incorrectos, etc.
    both_correct = (correct_1 * correct_2).sum().item()
    both_incorrect = ((1 - correct_1) * (1 - correct_2)).sum().item()
    one_correct_other_incorrect = (
        ((correct_1 * (1 - correct_2)) + ((1 - correct_1) * correct_2)).sum().item()
    )

    # Chi-squared para McNemar: (|b - c| - 1)^2 / (b + c)
    # Donde b = uno correcto, otro incorrecto (1->0)
    # c = uno correcto, otro incorrecto (0->1)
    # En la simplificación, b + c = one_correct_other_incorrect
    # b - c = (correct_1 * (1 - correct_2)).sum() - ((1 - correct_1) * correct_2).sum()
    b = (correct_1 * (1 - correct_2)).sum().item()
    c = ((1 - correct_1) * correct_2).sum().item()

    if (b + c) == 0:
        print("Test McNemar: No hay diferencias entre modelos.")
        return float("nan"), 1.0  # p_valor = 1.0 si no hay diferencias

    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)

    return chi2, p_value


def bootstrap_confidence_interval(
    metric_func, y_true, y_pred_or_proba, n_bootstrap=1000, alpha=0.05
):
    """
    Calcula intervalos de confianza bootstrap para una métrica.
    metric_func: función que toma (y_true, y_pred_or_proba) y devuelve un valor escalar
    """
    metrics = []
    n_samples = len(y_true)

    for _ in range(n_bootstrap):
        # Muestreo con reemplazo
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        if isinstance(y_pred_or_proba, tuple):
            # Si es una tupla, asumimos (y_pred, y_pred_proba)
            y_pred_boot = y_pred_or_proba[0][indices]
            y_pred_proba_boot = y_pred_or_proba[1][indices]
            metric_val = metric_func(y_true_boot, (y_pred_boot, y_pred_proba_boot))
        else:
            y_pred_boot_or_proba = y_pred_or_proba[indices]
            metric_val = metric_func(y_true_boot, y_pred_boot_or_proba)

        metrics.append(metric_val)

    # Calcular percentiles
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    ci_lower = np.percentile(metrics, lower_percentile)
    ci_upper = np.percentile(metrics, upper_percentile)

    return ci_lower, ci_upper
