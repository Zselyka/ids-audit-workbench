"""Post-hoc temperature scaling, ECE measurement, and SOC alert triage routing.

Solves the confidence-miscalibration failure exposed during the NSL-KDD CNN-LSTM
live audit, where raw sigmoid outputs polarized near ``0.001`` or ``0.999`` and
assigned benign false alarms a ``0.999`` threat probability—rendering thresholded
analyst escalation useless until probabilities are calibrated post-hoc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, overload

import numpy as np

AUTO_BENIGN = "AUTO_BENIGN"
HUMAN_SOC_REVIEW = "HUMAN_SOC_REVIEW"
HIGH_CONF_ALERT = "HIGH_CONF_ALERT"


@dataclass(frozen=True)
class ReliabilityBin:
    """Per-bin calibration statistics for reliability-diagram inspection."""

    bin_index: int
    lower: float
    upper: float
    count: int
    avg_confidence: float
    empirical_accuracy: float
    abs_gap: float


@dataclass(frozen=True)
class TemperatureCalibrationReport:
    """Diagnostic summary of post-hoc temperature scaling on validation logits."""

    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    iterations: int


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute elementwise logistic sigmoid without exp() overflow."""
    arr = np.asarray(x, dtype=np.float64)
    pos_mask = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-arr[pos_mask]))
    exp_x = np.exp(arr[~pos_mask])
    out[~pos_mask] = exp_x / (1.0 + exp_x)
    return out


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute row-wise softmax with max-shift numerical stability."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _validate_logits_and_labels(
    logits: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate binary or multiclass logits paired with integer labels.

    Returns ``(logits_arr, y_arr, is_binary)``.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true)

    if y.ndim != 1 or y.size == 0:
        raise ValueError(f"y_true must be a non-empty 1D array; got shape {y.shape}.")
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError(f"y_true must have an integer dtype; got {y.dtype}.")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits contain non-finite (NaN or Inf) values.")

    if z.ndim == 1 or (z.ndim == 2 and z.shape[1] == 1):
        z_flat = z.ravel()
        if z_flat.shape[0] != y.shape[0]:
            raise ValueError(
                f"Sample count mismatch: logits has {z_flat.shape[0]}, y_true has {y.shape[0]}."
            )
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("Binary logits require y_true values strictly in {0, 1}.")
        return z_flat, y.astype(np.int64, copy=False), True

    if z.ndim == 2 and z.shape[1] >= 2:
        if z.shape[0] != y.shape[0]:
            raise ValueError(
                f"Sample count mismatch: logits has {z.shape[0]}, y_true has {y.shape[0]}."
            )
        num_classes = int(z.shape[1])
        if np.any(y < 0) or np.any(y >= num_classes):
            raise ValueError(
                f"Multiclass y_true indices must lie in [0, {num_classes - 1}]."
            )
        return z, y.astype(np.int64, copy=False), False

    raise ValueError(
        f"Unsupported logits shape {z.shape}; expected (n,), (n, 1), or (n, C)."
    )


def _nll_grad_hess_binary(
    z: np.ndarray,
    y: np.ndarray,
    beta: float,
) -> tuple[float, float, float]:
    """Compute binary cross-entropy NLL and its 1st/2nd derivatives wrt beta = 1/T."""
    scaled = beta * z
    nll = float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))
    p = _stable_sigmoid(scaled)
    grad = float(np.mean((p - y) * z))
    hess = float(np.mean(p * (1.0 - p) * (z * z)))
    return nll, grad, hess


def _nll_grad_hess_multiclass(
    z: np.ndarray,
    y: np.ndarray,
    beta: float,
) -> tuple[float, float, float]:
    """Compute multiclass NLL and its 1st/2nd derivatives wrt beta = 1/T."""
    scaled = beta * z
    max_s = np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = max_s[:, 0] + np.log(np.sum(np.exp(scaled - max_s), axis=1))
    row_idx = np.arange(z.shape[0])
    true_z = z[row_idx, y]
    nll = float(np.mean(log_sum_exp - beta * true_z))

    probs = _stable_softmax(scaled)
    expected_z = np.sum(probs * z, axis=1)
    grad = float(np.mean(expected_z - true_z))
    var_z = np.sum(probs * ((z - expected_z[:, None]) ** 2), axis=1)
    hess = float(np.mean(var_z))
    return nll, grad, hess


def _optimize_temperature_scalar(
    z: np.ndarray,
    y: np.ndarray,
    is_binary: bool,
    t_min: float,
    t_max: float,
    tol: float,
    max_iter: int,
) -> tuple[float, float, float, int]:
    """Minimize strictly convex NLL(beta * z, y) over beta in [1/t_max, 1/t_min]."""
    if t_min <= 0.0 or t_max <= t_min:
        raise ValueError(f"Require 0 < t_min < t_max; got t_min={t_min}, t_max={t_max}.")

    eval_fn = _nll_grad_hess_binary if is_binary else _nll_grad_hess_multiclass
    nll_before, _, _ = eval_fn(z, y, 1.0)

    beta_lo = 1.0 / t_max
    beta_hi = 1.0 / t_min

    nll_lo, grad_lo, _ = eval_fn(z, y, beta_lo)
    if grad_lo >= 0.0:
        return t_max, nll_before, nll_lo, 1

    nll_hi, grad_hi, _ = eval_fn(z, y, beta_hi)
    if grad_hi <= 0.0:
        return t_min, nll_before, nll_hi, 1

    # Unique interior root exists because NLL(beta) is convex with grad_lo < 0 < grad_hi.
    beta = min(max(1.0, beta_lo), beta_hi)
    iterations = 0
    for iteration in range(1, max_iter + 1):
        iterations = iteration
        nll_cur, grad_cur, hess_cur = eval_fn(z, y, beta)
        if abs(grad_cur) <= tol or (beta_hi - beta_lo) <= tol * max(1.0, beta):
            return 1.0 / beta, nll_before, nll_cur, iterations

        if grad_cur < 0.0:
            beta_lo = beta
        else:
            beta_hi = beta

        # Safeguarded Newton step inside the active bracket; fall back to bisection.
        if hess_cur > 1e-15:
            newton_beta = beta - grad_cur / hess_cur
            if beta_lo < newton_beta < beta_hi:
                beta = newton_beta
                continue
        beta = 0.5 * (beta_lo + beta_hi)

    nll_final, _, _ = eval_fn(z, y, beta)
    return 1.0 / beta, nll_before, nll_final, iterations


def apply_temperature(
    logits: Sequence[float] | np.ndarray,
    T: float | TemperatureCalibrationReport,
) -> np.ndarray:
    """Scale raw logits by ``1 / T`` and map to calibrated probabilities.

    Args:
        logits: Raw unnormalized logits of shape ``(n,)``, ``(n, 1)``, or ``(n, C)``.
        T: Positive temperature scalar (``T > 1`` softens overconfident predictions;
            ``T < 1`` sharpens underconfident predictions) or a
            ``TemperatureCalibrationReport``.

    Returns:
        Calibrated probabilities preserving the original shape of ``logits``.
    """
    temperature = float(T.temperature if isinstance(T, TemperatureCalibrationReport) else T)
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature T must be finite and > 0; got {temperature}.")

    z = np.asarray(logits, dtype=np.float64)
    if z.size == 0:
        raise ValueError("logits must be non-empty.")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits contain non-finite (NaN or Inf) values.")

    scaled = z / temperature
    if z.ndim == 1 or (z.ndim == 2 and z.shape[1] == 1):
        return _stable_sigmoid(scaled)
    if z.ndim == 2 and z.shape[1] >= 2:
        return _stable_softmax(scaled)

    raise ValueError(
        f"Unsupported logits shape {z.shape}; expected (n,), (n, 1), or (n, C)."
    )


def fit_temperature(
    logits: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 25.0,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> float:
    """Fit post-hoc temperature ``T > 0`` minimizing NLL on validation logits.

    Uses pure-NumPy safeguarded Newton-Bisection on the strictly convex inverse-
    temperature objective ``L(beta) = NLL(beta * logits, y_true)``, requiring no
    external optimization dependencies.

    Args:
        logits: Raw validation logits of shape ``(n,)``, ``(n, 1)``, or ``(n, C)``.
        y_true: Ground-truth validation labels of shape ``(n,)``.
        t_min: Lower search bound for ``T``.
        t_max: Upper search bound for ``T``.
        tol: Gradient/bracket convergence tolerance.
        max_iter: Maximum Newton-Bisection iterations.

    Returns:
        Optimal scalar temperature ``T > 0``.
    """
    z, y, is_binary = _validate_logits_and_labels(logits, y_true)
    temperature, _, _, _ = _optimize_temperature_scalar(
        z, y, is_binary, t_min=t_min, t_max=t_max, tol=tol, max_iter=max_iter
    )
    return float(temperature)


def fit_temperature_report(
    logits: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    *,
    n_bins: int = 15,
    t_min: float = 0.05,
    t_max: float = 25.0,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> TemperatureCalibrationReport:
    """Fit temperature ``T`` and return full NLL + ECE before/after diagnostics."""
    z, y, is_binary = _validate_logits_and_labels(logits, y_true)
    temperature, nll_before, nll_after, iterations = _optimize_temperature_scalar(
        z, y, is_binary, t_min=t_min, t_max=t_max, tol=tol, max_iter=max_iter
    )
    probs_before = apply_temperature(logits, 1.0)
    probs_after = apply_temperature(logits, temperature)
    ece_before = expected_calibration_error(probs_before, y, n_bins=n_bins)
    ece_after = expected_calibration_error(probs_after, y, n_bins=n_bins)

    return TemperatureCalibrationReport(
        temperature=float(temperature),
        nll_before=float(nll_before),
        nll_after=float(nll_after),
        ece_before=float(ece_before),
        ece_after=float(ece_after),
        iterations=iterations,
    )


def _extract_confidence_and_correctness(
    probs: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-label confidence and binary correctness for binary or multiclass probs."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true)

    if y.ndim != 1 or y.size == 0:
        raise ValueError(f"y_true must be a non-empty 1D array; got shape {y.shape}.")
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError(f"y_true must have integer dtype; got {y.dtype}.")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs contain non-finite values.")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("probs must lie strictly within [0.0, 1.0].")

    if p.ndim == 1 or (p.ndim == 2 and p.shape[1] == 1):
        p_flat = p.ravel()
        if p_flat.shape[0] != y.shape[0]:
            raise ValueError(
                f"Length mismatch: probs has {p_flat.shape[0]}, y_true has {y.shape[0]}."
            )
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("Binary probabilities require y_true values in {0, 1}.")
        preds = (p_flat >= 0.5).astype(np.int64)
        confidences = np.where(preds == 1, p_flat, 1.0 - p_flat)
        correct = (preds == y).astype(np.float64)
        return confidences, correct

    if p.ndim == 2 and p.shape[1] >= 2:
        if p.shape[0] != y.shape[0]:
            raise ValueError(
                f"Length mismatch: probs has {p.shape[0]}, y_true has {y.shape[0]}."
            )
        if np.any(y < 0) or np.any(y >= p.shape[1]):
            raise ValueError(f"y_true labels out of bounds for {p.shape[1]} classes.")
        preds = np.argmax(p, axis=1)
        confidences = np.max(p, axis=1)
        correct = (preds == y).astype(np.float64)
        return confidences, correct

    raise ValueError(
        f"Unsupported probs shape {p.shape}; expected (n,), (n, 1), or (n, C)."
    )


def reliability_diagram_bins(
    probs: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    n_bins: int = 15,
) -> list[ReliabilityBin]:
    """Partition predictions into equal-width confidence bins for calibration auditing."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}.")

    confidences, correct = _extract_confidence_and_correctness(probs, y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []

    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)

        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                ReliabilityBin(
                    bin_index=idx,
                    lower=low,
                    upper=high,
                    count=0,
                    avg_confidence=0.0,
                    empirical_accuracy=0.0,
                    abs_gap=0.0,
                )
            )
        else:
            avg_conf = float(np.mean(confidences[mask]))
            emp_acc = float(np.mean(correct[mask]))
            bins.append(
                ReliabilityBin(
                    bin_index=idx,
                    lower=low,
                    upper=high,
                    count=count,
                    avg_confidence=avg_conf,
                    empirical_accuracy=emp_acc,
                    abs_gap=abs(emp_acc - avg_conf),
                )
            )

    return bins


def expected_calibration_error(
    probs: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Guo et al. (2017) Expected Calibration Error (ECE).

    ``ECE = sum_m (|B_m| / n) * |acc(B_m) - conf(B_m)|`` over ``n_bins`` equal-width
    confidence intervals in ``[0, 1]``. Lower is better (``0.0`` = perfectly calibrated).
    """
    bins = reliability_diagram_bins(probs, y_true, n_bins=n_bins)
    total = sum(b.count for b in bins)
    if total == 0:
        return 0.0
    return float(sum((b.count / total) * b.abs_gap for b in bins))


@overload
def route_soc_triage(
    probs: float,
    low_th: float = 0.15,
    high_th: float = 0.85,
) -> str: ...


@overload
def route_soc_triage(
    probs: Sequence[float] | np.ndarray,
    low_th: float = 0.15,
    high_th: float = 0.85,
) -> list[str]: ...


def route_soc_triage(
    probs: float | Sequence[float] | np.ndarray,
    low_th: float = 0.15,
    high_th: float = 0.85,
) -> str | list[str]:
    """Route calibrated attack probabilities into three SOC operational tiers.

    - ``p < low_th``  -> ``AUTO_BENIGN`` (suppress alert)
    - ``low_th <= p < high_th`` -> ``HUMAN_SOC_REVIEW`` (analyst triage queue)
    - ``p >= high_th`` -> ``HIGH_CONF_ALERT`` (priority incident escalation)

    Args:
        probs: Single scalar attack probability or 1D / ``(n, 1)`` / ``(n, 2)`` array
            of probabilities in ``[0, 1]``. For ``(n, 2)`` softmax arrays, column 1
            is interpreted as the attack probability.
        low_th: Upper bound for automatic benign suppression.
        high_th: Lower bound for high-confidence alert escalation.

    Returns:
        A single tier string when given a scalar float, or a ``list[str]`` for arrays.
    """
    if not (0.0 <= low_th < high_th <= 1.0):
        raise ValueError(
            f"Require 0.0 <= low_th < high_th <= 1.0; got low_th={low_th}, high_th={high_th}."
        )

    if isinstance(probs, (int, float, np.floating, np.integer)):
        val = float(probs)
        if not np.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"Probability must lie in [0, 1]; got {val}.")
        if val < low_th:
            return AUTO_BENIGN
        if val >= high_th:
            return HIGH_CONF_ALERT
        return HUMAN_SOC_REVIEW

    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("probs array must be non-empty.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("All probabilities must be finite values in [0.0, 1.0].")

    if arr.ndim == 1:
        attack_probs = arr
    elif arr.ndim == 2 and arr.shape[1] == 1:
        attack_probs = arr.ravel()
    elif arr.ndim == 2 and arr.shape[1] == 2:
        attack_probs = arr[:, 1]
    else:
        raise ValueError(
            f"route_soc_triage expects scalar, (n,), (n, 1), or (n, 2) probs; got {arr.shape}."
        )

    decisions: list[str] = []
    for p in attack_probs:
        if p < low_th:
            decisions.append(AUTO_BENIGN)
        elif p >= high_th:
            decisions.append(HIGH_CONF_ALERT)
        else:
            decisions.append(HUMAN_SOC_REVIEW)
    return decisions


def summarize_soc_triage(decisions: Sequence[str]) -> dict[str, int]:
    """Count flows routed to each SOC triage tier."""
    summary = {
        AUTO_BENIGN: 0,
        HUMAN_SOC_REVIEW: 0,
        HIGH_CONF_ALERT: 0,
    }
    for decision in decisions:
        if decision not in summary:
            raise ValueError(f"Unknown triage decision {decision!r}.")
        summary[decision] += 1
    return summary
