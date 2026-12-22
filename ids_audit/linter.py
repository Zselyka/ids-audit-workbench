"""Pipeline hygiene linters catching silent SecML notebook and tensor defects.

Encodes three reproducible failure modes uncovered during the NSL-KDD CNN-LSTM
replication audit:
1. Calling ``np.argmax(probs, axis=1)`` on ``(n, 1)`` sigmoid outputs, silently
   collapsing every predicted label to class ``0``.
2. Exact train/test row overlap from leaky splits or test-side feature selection.
3. Mixing 2D dense inputs (ANN) with 3D sequence tensors (CNN-LSTM/BiGRU) inside
   heterogeneous ensembles without explicit rank guards.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class SigmoidArgmaxLintResult:
    """Result of checking a probability array for the ``(n, 1)`` argmax trap."""

    bug_detected: bool
    input_shape: tuple[int, ...]
    argmax_unique_classes: tuple[int, ...]
    threshold_positive_count: int
    silently_dropped_positives: int
    recommended_preds: np.ndarray
    message: str


@dataclass(frozen=True)
class DatasetLeakageReport:
    """Exact row-level SHA-256 overlap report between training and test splits."""

    leakage_detected: bool
    train_count: int
    test_count: int
    unique_train_rows: int
    unique_test_rows: int
    leaked_unique_rows: int
    leaked_train_indices: tuple[int, ...]
    leaked_test_indices: tuple[int, ...]
    leakage_rate_test: float
    message: str


@dataclass(frozen=True)
class ModelInputSpec:
    """Tensor rank and optional dimension contract for a single ensemble member."""

    name: str
    expected_rank: int
    expected_features: int | None = None
    expected_timesteps: int | None = None


@dataclass(frozen=True)
class EnsembleRankReport:
    """Validation report for mixed 2D/3D ensemble tensor dispatching."""

    valid: bool
    batch_size: int | None
    dispatch_map: dict[str, str]
    shapes: dict[str, tuple[int, ...]]
    errors: tuple[str, ...]


def check_binary_sigmoid_argmax_bug(
    probs: Sequence[Any] | np.ndarray,
    *,
    threshold: float = 0.5,
) -> SigmoidArgmaxLintResult:
    """Detect ``(n, 1)`` sigmoid arrays where ``np.argmax(..., axis=1)`` collapses to zeros.

    Keras binary classifiers ending in ``Dense(1, activation="sigmoid")`` emit
    arrays of shape ``(n, 1)``. Passing that shape to ``np.argmax(probs, axis=1)``
    always returns index ``0`` for every sample, turning ensemble evaluations and
    weight grid searches into all-benign no-ops.

    Args:
        probs: Predicted probability array (``(n, 1)``, ``(n,)``, or ``(n, 2)``).
        threshold: Decision threshold used for the recommended binary predictions.

    Returns:
        A ``SigmoidArgmaxLintResult`` flagging the bug, counting silently erased
        positive predictions, and providing safe thresholded predictions.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1]; got {threshold}.")

    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("probs array must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs array contains non-finite (NaN or Inf) values.")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(
            "probs values must lie in [0.0, 1.0]; pass calibrated probabilities, "
            "not unnormalized logits."
        )

    if arr.ndim == 2 and arr.shape[1] == 1:
        broken_preds = np.argmax(arr, axis=1)
        safe_preds = (arr.ravel() > threshold).astype(np.int64)
        dropped = int(np.sum((safe_preds == 1) & (broken_preds == 0)))
        return SigmoidArgmaxLintResult(
            bug_detected=True,
            input_shape=tuple(int(dim) for dim in arr.shape),
            argmax_unique_classes=tuple(int(c) for c in np.unique(broken_preds)),
            threshold_positive_count=int(np.sum(safe_preds == 1)),
            silently_dropped_positives=dropped,
            recommended_preds=safe_preds,
            message=(
                f"Detected (n, 1) sigmoid output with shape {arr.shape}: "
                f"np.argmax(probs, axis=1) collapses 100% of predictions to class 0, "
                f"silently erasing {dropped} positive detections at threshold={threshold}. "
                f"Use (probs.ravel() > {threshold}).astype(int) instead."
            ),
        )

    if arr.ndim == 1:
        safe_preds = (arr > threshold).astype(np.int64)
        return SigmoidArgmaxLintResult(
            bug_detected=False,
            input_shape=tuple(int(dim) for dim in arr.shape),
            argmax_unique_classes=(),
            threshold_positive_count=int(np.sum(safe_preds == 1)),
            silently_dropped_positives=0,
            recommended_preds=safe_preds,
            message=(
                f"1D probability vector {arr.shape} detected; threshold directly with "
                f"(probs > {threshold}).astype(int) (do not call np.argmax(..., axis=1))."
            ),
        )

    if arr.ndim == 2 and arr.shape[1] >= 2:
        argmax_preds = np.argmax(arr, axis=1).astype(np.int64)
        positive_count = int(np.sum(argmax_preds == 1)) if arr.shape[1] == 2 else int(
            np.sum(argmax_preds > 0)
        )
        return SigmoidArgmaxLintResult(
            bug_detected=False,
            input_shape=tuple(int(dim) for dim in arr.shape),
            argmax_unique_classes=tuple(int(c) for c in np.unique(argmax_preds)),
            threshold_positive_count=positive_count,
            silently_dropped_positives=0,
            recommended_preds=argmax_preds,
            message=(
                f"Multi-column probability matrix {arr.shape} is compatible with "
                "np.argmax(probs, axis=1)."
            ),
        )

    raise ValueError(
        f"Unsupported probability array rank {arr.ndim} with shape {arr.shape}; "
        "expected 1D (n,) or 2D (n, c)."
    )


def _canonicalize_value(val: Any, round_decimals: int | None) -> str:
    """Serialize a single cell canonically so identical rows hash identically."""
    if isinstance(val, (bool, np.bool_)):
        return f"B:{int(val)}"
    if isinstance(val, (int, np.integer)):
        return f"I:{int(val)}"
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval):
            return "F:NaN"
        if round_decimals is not None:
            fval = round(fval, round_decimals)
        if fval == 0.0:
            fval = 0.0  # Normalize -0.0 to +0.0.
        return f"F:{fval:.12g}" if round_decimals is None else f"F:{fval:.{round_decimals}f}"
    return f"S:{val!r}"


def _hash_row(row: Sequence[Any], round_decimals: int | None) -> str:
    """Compute a deterministic SHA-256 digest for one tabular feature row."""
    canonical = "|".join(_canonicalize_value(v, round_decimals) for v in row)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _coerce_rows(rows: Iterable[Sequence[Any]] | np.ndarray, split_name: str) -> list[tuple[Any, ...]]:
    """Coerce an array or iterable of rows into a validated list of equal-width tuples."""
    if isinstance(rows, np.ndarray):
        if rows.ndim != 2:
            raise ValueError(
                f"{split_name} must be a 2D row matrix; got shape {rows.shape}."
            )
        coerced = [tuple(row.tolist()) for row in rows]
    else:
        coerced = [tuple(row) for row in rows]

    if not coerced:
        raise ValueError(f"{split_name} must contain at least one row.")

    width = len(coerced[0])
    if width == 0:
        raise ValueError(f"{split_name} rows must contain at least one feature.")
    for idx, row in enumerate(coerced):
        if len(row) != width:
            raise ValueError(
                f"{split_name} row {idx} has {len(row)} columns; expected {width}."
            )
    return coerced


def check_dataset_leakage(
    train_rows: Iterable[Sequence[Any]] | np.ndarray,
    test_rows: Iterable[Sequence[Any]] | np.ndarray,
    *,
    round_decimals: int | None = None,
) -> DatasetLeakageReport:
    """Hash canonicalized feature rows to detect exact train/test split leakage.

    Catches duplicate records straddling training and evaluation splits caused by
    improper shuffling, missing deduplication, or leaky preprocessing/RFECV cells.

    Args:
        train_rows: 2D array or iterable of training feature rows.
        test_rows: 2D array or iterable of test feature rows.
        round_decimals: Optional float rounding precision before hashing.

    Returns:
        A ``DatasetLeakageReport`` detailing exact overlap indices and leakage rate.
    """
    if round_decimals is not None and round_decimals < 0:
        raise ValueError(f"round_decimals must be >= 0; got {round_decimals}.")

    train_list = _coerce_rows(train_rows, "train_rows")
    test_list = _coerce_rows(test_rows, "test_rows")

    if len(train_list[0]) != len(test_list[0]):
        raise ValueError(
            f"Feature width mismatch between train ({len(train_list[0])}) "
            f"and test ({len(test_list[0])})."
        )

    train_hashes: dict[str, list[int]] = {}
    for idx, row in enumerate(train_list):
        digest = _hash_row(row, round_decimals)
        train_hashes.setdefault(digest, []).append(idx)

    test_hashes: dict[str, list[int]] = {}
    leaked_test_indices: list[int] = []
    leaked_digests: set[str] = set()

    for idx, row in enumerate(test_list):
        digest = _hash_row(row, round_decimals)
        test_hashes.setdefault(digest, []).append(idx)
        if digest in train_hashes:
            leaked_test_indices.append(idx)
            leaked_digests.add(digest)

    leaked_train_indices = sorted(
        idx for digest in leaked_digests for idx in train_hashes[digest]
    )
    leakage_detected = len(leaked_test_indices) > 0
    leakage_rate = float(len(leaked_test_indices) / len(test_list))

    if leakage_detected:
        message = (
            f"Exact train/test leakage detected: {len(leaked_test_indices)} of "
            f"{len(test_list)} test rows ({leakage_rate:.2%}) match "
            f"{len(leaked_digests)} unique training row hash(es)."
        )
    else:
        message = (
            f"Zero exact row overlap detected across {len(train_list)} train rows "
            f"and {len(test_list)} test rows."
        )

    return DatasetLeakageReport(
        leakage_detected=leakage_detected,
        train_count=len(train_list),
        test_count=len(test_list),
        unique_train_rows=len(train_hashes),
        unique_test_rows=len(test_hashes),
        leaked_unique_rows=len(leaked_digests),
        leaked_train_indices=tuple(leaked_train_indices),
        leaked_test_indices=tuple(leaked_test_indices),
        leakage_rate_test=leakage_rate,
        message=message,
    )


def _normalize_model_specs(
    model_specs: Sequence[ModelInputSpec | Mapping[str, Any]] | Mapping[str, int],
) -> list[ModelInputSpec]:
    """Normalize supported specification forms into ``ModelInputSpec`` instances."""
    specs: list[ModelInputSpec] = []
    if isinstance(model_specs, Mapping):
        for name, rank in model_specs.items():
            specs.append(ModelInputSpec(name=str(name), expected_rank=int(rank)))
    else:
        for item in model_specs:
            if isinstance(item, ModelInputSpec):
                specs.append(item)
            elif isinstance(item, Mapping):
                specs.append(
                    ModelInputSpec(
                        name=str(item["name"]),
                        expected_rank=int(item["expected_rank"]),
                        expected_features=item.get("expected_features"),
                        expected_timesteps=item.get("expected_timesteps"),
                    )
                )
            else:
                raise TypeError(
                    f"Unsupported model spec entry {type(item).__name__}; expected "
                    "ModelInputSpec, dict, or {model_name: expected_rank} mapping."
                )

    if not specs:
        raise ValueError("model_specs must specify at least one model.")
    return specs


def validate_ensemble_input_ranks(
    model_specs: Sequence[ModelInputSpec | Mapping[str, Any]] | Mapping[str, int],
    X_2d: np.ndarray,
    X_3d: np.ndarray,
    *,
    raise_on_error: bool = False,
) -> EnsembleRankReport:
    """Validate mixed 2D (ANN) and 3D (CNN-LSTM/RNN) input tensors before scoring.

    Prevents rank-mismatch ``ValueError`` failures when combining dense tabular
    networks expecting ``(batch, features)`` with convolutional/recurrent models
    expecting ``(batch, timesteps, channels)``.

    Args:
        model_specs: Either a ``{model_name: rank}`` mapping or a sequence of
            ``ModelInputSpec`` / dict specifications.
        X_2d: Candidate 2D tabular feature matrix of shape ``(n, features)``.
        X_3d: Candidate 3D sequence tensor of shape ``(n, timesteps, channels)``.
        raise_on_error: If ``True``, raises ``ValueError`` when any check fails.

    Returns:
        An ``EnsembleRankReport`` mapping each valid model name to ``"X_2d"`` or
        ``"X_3d"``, along with any detected structural errors.
    """
    specs = _normalize_model_specs(model_specs)
    arr_2d = np.asarray(X_2d)
    arr_3d = np.asarray(X_3d)

    errors: list[str] = []
    dispatch_map: dict[str, str] = {}
    shapes = {
        "X_2d": tuple(int(dim) for dim in arr_2d.shape),
        "X_3d": tuple(int(dim) for dim in arr_3d.shape),
    }

    if arr_2d.ndim != 2:
        errors.append(
            f"X_2d must have rank 2 (n, features); got rank {arr_2d.ndim} with shape {arr_2d.shape}."
        )
    if arr_3d.ndim != 3:
        errors.append(
            f"X_3d must have rank 3 (n, timesteps, channels); got rank {arr_3d.ndim} with shape {arr_3d.shape}."
        )

    batch_size: int | None = None
    if arr_2d.ndim >= 1 and arr_3d.ndim >= 1:
        if arr_2d.shape[0] == 0 or arr_3d.shape[0] == 0:
            errors.append("Input tensors must contain at least one sample (batch_size > 0).")
        elif arr_2d.shape[0] != arr_3d.shape[0]:
            errors.append(
                f"Batch size mismatch between X_2d ({arr_2d.shape[0]}) and X_3d ({arr_3d.shape[0]})."
            )
        else:
            batch_size = int(arr_2d.shape[0])

    if arr_2d.ndim == 2 and arr_3d.ndim == 3:
        features_2d = int(arr_2d.shape[1])
        elements_3d = int(arr_3d.shape[1] * arr_3d.shape[2])
        if features_2d != elements_3d:
            errors.append(
                f"Per-sample feature count mismatch: X_2d has {features_2d} features, "
                f"while X_3d carries timesteps*channels = {arr_3d.shape[1]}*{arr_3d.shape[2]} = {elements_3d}."
            )

    seen_names: set[str] = set()
    for spec in specs:
        if spec.name in seen_names:
            errors.append(f"Duplicate model name '{spec.name}' in model_specs.")
            continue
        seen_names.add(spec.name)

        if spec.expected_rank == 2:
            if arr_2d.ndim == 2:
                if (
                    spec.expected_features is not None
                    and arr_2d.shape[1] != spec.expected_features
                ):
                    errors.append(
                        f"Model '{spec.name}' expects {spec.expected_features} features in X_2d, "
                        f"but got {arr_2d.shape[1]}."
                    )
                else:
                    dispatch_map[spec.name] = "X_2d"
        elif spec.expected_rank == 3:
            if arr_3d.ndim == 3:
                if (
                    spec.expected_timesteps is not None
                    and arr_3d.shape[1] != spec.expected_timesteps
                ):
                    errors.append(
                        f"Model '{spec.name}' expects {spec.expected_timesteps} timesteps in X_3d, "
                        f"but got {arr_3d.shape[1]}."
                    )
                elif (
                    spec.expected_features is not None
                    and arr_3d.shape[2] != spec.expected_features
                    and arr_3d.shape[1] * arr_3d.shape[2] != spec.expected_features
                ):
                    errors.append(
                        f"Model '{spec.name}' expects {spec.expected_features} features in X_3d, "
                        f"but got shape {arr_3d.shape}."
                    )
                else:
                    dispatch_map[spec.name] = "X_3d"
        else:
            errors.append(
                f"Model '{spec.name}' declared unsupported expected_rank={spec.expected_rank}; "
                "supported ranks are 2 (dense ANN) and 3 (sequence CNN-LSTM/RNN)."
            )

    report = EnsembleRankReport(
        valid=len(errors) == 0,
        batch_size=batch_size,
        dispatch_map=dispatch_map,
        shapes=shapes,
        errors=tuple(errors),
    )

    if raise_on_error and not report.valid:
        raise ValueError("Ensemble tensor rank validation failed: " + "; ".join(report.errors))

    return report
