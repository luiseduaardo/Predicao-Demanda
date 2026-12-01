import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def to_units(y_pred_log: np.ndarray) -> np.ndarray:
    """Reescala de log1p pra unidades."""
    return np.clip(np.expm1(y_pred_log), 0, None)


def regression_metrics(y_true_raw, y_pred_log, y_true_log) -> dict:
    y_true_raw = np.asarray(y_true_raw, dtype=float)
    y_pred_raw = to_units(np.asarray(y_pred_log, dtype=float))

    denom = np.sum(np.abs(y_true_raw))
    wape = float(np.sum(np.abs(y_true_raw - y_pred_raw)) / denom) if denom > 0 else np.nan
    bias = float(np.sum(y_pred_raw - y_true_raw) / denom) if denom > 0 else np.nan

    return {
        "rmse_log": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw))),
        "mae": float(mean_absolute_error(y_true_raw, y_pred_raw)),
        "wape": wape,
        "bias": bias
    }
