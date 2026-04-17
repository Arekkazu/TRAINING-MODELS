# src/evaluation/statistical_tests.py

import numpy as np
import scipy.stats as stats
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def delong_test(y_true, y_pred_proba_1, y_pred_proba_2, num_classes):
    """
    Test DeLong para comparar dos AUCs (implementación simplificada).
    Basado en: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4169896/
    Nota: La implementación completa es compleja; esta es una aproximación.
    """
    # Calcular AUCs
    auc1 = roc_auc_score(y_true, y_pred_proba_1, multi_class="ovr", average="macro")
    auc2 = roc_auc_score(y_true, y_pred_proba_2, multi_class="ovr", average="macro")

    # Aproximación simple: diferencia de AUCs y p-valor asintótico
    # (La implementación real requiere cálculo de U-statistics)
    diff_auc = auc1 - auc2

    # Estimar varianza de la diferencia (aproximación)
    # Esta es una simplificación; en la práctica, se usa la varianza de DeLong
    # Para este ejemplo, usaremos una estimación basada en bootstrap
    n_bootstrap = 1000
    auc_diffs = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y_true), size=len(y_true), replace=True)
        y_true_boot = y_true[indices]
        y_pred_proba_1_boot = y_pred_proba_1[indices]
        y_pred_proba_2_boot = y_pred_proba_2[indices]

        auc1_boot = roc_auc_score(
            y_true_boot, y_pred_proba_1_boot, multi_class="ovr", average="macro"
        )
        auc2_boot = roc_auc_score(
            y_true_boot, y_pred_proba_2_boot, multi_class="ovr", average="macro"
        )
        auc_diffs.append(auc1_boot - auc2_boot)

    std_diff = np.std(auc_diffs)
    if std_diff == 0:
        z_score = 0
    else:
        z_score = diff_auc / std_diff

    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))  # Two-tailed test

    return diff_auc, p_value


def mcnemar_test(y_true, y_pred_1, y_pred_2):
    """
    Test McNemar para comparar dos clasificadores.
    Se aplica a pares de predicciones para cada muestra.
    """
    # Tabla de contingencia
    # b: pred1 correcta, pred2 incorrecta
    # c: pred1 incorrecta, pred2 correcta
    correct_1 = (y_true == y_pred_1).astype(int)
    correct_2 = (y_true == y_pred_2).astype(int)

    b = np.sum(correct_1 & (1 - correct_2))  # Pred1 correcta, Pred2 incorrecta
    c = np.sum((1 - correct_1) & correct_2)  # Pred1 incorrecta, Pred2 correcta

    if b + c == 0:
        # No hay diferencias
        chi2 = 0
        p_value = 1.0
    else:
        # Chi-squared statistic for McNemar's test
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
