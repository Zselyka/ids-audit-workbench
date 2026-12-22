"""Multiclass SecML prediction auditing and minority-class blind-spot detection.

Directly addresses the aggregate-metric masking trap observed in published IDS
benchmarks such as SecurityBERT (98.2% accuracy masking 0.40 ransomware and 0.00
fingerprinting recall) and CHCG (99.84% weighted accuracy masking 0.0245 SQLi F1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

CRITICAL_BLIND_SPOT = "CRITICAL_BLIND_SPOT"
MINORITY_LOW_F1 = "MINORITY_LOW_F1"
WEIGHTED_MACRO_DIVERGENCE = "WEIGHTED_MACRO_DIVERGENCE"


@dataclass(frozen=True)
class ClassMetric:
    """Per-class classification metrics derived from a confusion matrix."""

    class_index: int
    class_name: str
    precision: float
    recall: float
    f1: float
    support: int
    tp: int
    fp: int
    fn: int


@dataclass(frozen=True)
class BlindSpotFlag:
    """Structured audit warning surfaced when aggregate accuracy hides class failure."""

    code: str
    severity: str
    class_name: str | None
    recall: float | None
    f1: float | None
    support: int | None
    message: str


@dataclass(frozen=True)
class MulticlassAuditReport:
    """Full SecML multiclass evaluation report with automatic blind-spot flags."""

    total_samples: int
    overall_accuracy: float
    weighted_f1: float
    macro_f1: float
    per_class: dict[str, ClassMetric]
    confusion_matrix: np.ndarray
    flags: tuple[BlindSpotFlag, ...] = field(default_factory=tuple)

    @property
    def has_critical_blind_spot(self) -> bool:
        """Return True if any class triggered CRITICAL_BLIND_SPOT."""
        return any(flag.code == CRITICAL_BLIND_SPOT for flag in self.flags)

    @property
    def critical_classes(self) -> list[str]:
        """Return class names flagged with CRITICAL_BLIND_SPOT."""
        return [
            flag.class_name
            for flag in self.flags
            if flag.code == CRITICAL_BLIND_SPOT and flag.class_name is not None
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into plain JSON-compatible Python types."""
        return {
            "total_samples": self.total_samples,
            "overall_accuracy": self.overall_accuracy,
            "weighted_f1": self.weighted_f1,
            "macro_f1": self.macro_f1,
            "has_critical_blind_spot": self.has_critical_blind_spot,
            "per_class": {
                name: {
                    "class_index": metric.class_index,
                    "precision": metric.precision,
                    "recall": metric.recall,
                    "f1": metric.f1,
                    "support": metric.support,
                    "tp": metric.tp,
                    "fp": metric.fp,
                    "fn": metric.fn,
                }
                for name, metric in self.per_class.items()
            },
            "flags": [
                {
                    "code": flag.code,
                    "severity": flag.severity,
                    "class_name": flag.class_name,
                    "recall": flag.recall,
                    "f1": flag.f1,
                    "support": flag.support,
                    "message": flag.message,
                }
                for flag in self.flags
            ],
        }

    def format_summary(self) -> str:
        """Render a concise tabular SecML audit summary for terminal/CI logs."""
        lines = [
            f"Samples: {self.total_samples:,} | "
            f"Overall Acc: {self.overall_accuracy:.4f} | "
            f"Weighted F1: {self.weighted_f1:.4f} | "
            f"Macro F1: {self.macro_f1:.4f}",
            "-" * 76,
            f"{'Class':<24} {'Support':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}",
        ]
        for name, m in self.per_class.items():
            lines.append(
                f"{name:<24} {m.support:>8d} {m.precision:>8.4f} {m.recall:>8.4f} {m.f1:>8.4f}"
            )
        if self.flags:
            lines.append("-" * 76)
            lines.append("Audit Flags:")
            for flag in self.flags:
                lines.append(f"  [{flag.severity}] {flag.code}: {flag.message}")
        return "\n".join(lines)


def _validate_label_arrays(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate and coerce ground-truth and predicted label arrays."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1D arrays; got shapes {yt.shape} and {yp.shape}."
        )
    if yt.size == 0 or yp.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred length mismatch: {yt.shape[0]} vs {yp.shape[0]}."
        )
    if not (np.issubdtype(yt.dtype, np.integer) and np.issubdtype(yp.dtype, np.integer)):
        raise TypeError(
            f"y_true and y_pred must have integer dtypes; got {yt.dtype} and {yp.dtype}."
        )
    if np.any(yt < 0) or np.any(yp < 0):
        raise ValueError("Class indices must be non-negative integers.")

    max_label = int(max(int(yt.max()), int(yp.max())))
    if class_names is None:
        resolved_names = [f"class_{idx}" for idx in range(max_label + 1)]
    else:
        resolved_names = [str(name) for name in class_names]
        if len(resolved_names) == 0:
            raise ValueError("class_names must be non-empty when provided.")
        if len(set(resolved_names)) != len(resolved_names):
            raise ValueError("class_names must contain unique names.")
        if max_label >= len(resolved_names):
            raise ValueError(
                f"Label index {max_label} out of bounds for {len(resolved_names)} class_names."
            )

    return yt.astype(np.int64, copy=False), yp.astype(np.int64, copy=False), resolved_names


def audit_multiclass_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
    *,
    accuracy_gate: float = 0.95,
    minority_recall_floor: float = 0.50,
    macro_gap_warning: float = 0.10,
) -> MulticlassAuditReport:
    """Audit multiclass IDS predictions and flag aggregate-accuracy blind spots.

    Computes overall accuracy, weighted F1, macro F1 (over classes with non-zero
    support), per-class Precision/Recall/F1/Support, and automatic audit flags.
    Whenever ``overall_accuracy >= accuracy_gate`` (default ``0.95``) yet any
    supported class has ``recall < minority_recall_floor`` (default ``0.50``),
    a ``CRITICAL_BLIND_SPOT`` flag is raised for that class.

    Args:
        y_true: Ground-truth integer class indices of shape ``(n,)``.
        y_pred: Predicted integer class indices of shape ``(n,)``.
        class_names: Optional ordered sequence of human-readable class labels.
        accuracy_gate: High-accuracy threshold above which silent minority
            collapse is treated as a critical masking hazard.
        minority_recall_floor: Minimum acceptable per-class recall.
        macro_gap_warning: Warn when ``weighted_f1 - macro_f1`` meets or exceeds
            this gap.

    Returns:
        A ``MulticlassAuditReport`` containing aggregate scores, per-class
        breakdown, confusion matrix, and blind-spot flags.
    """
    if not (0.0 <= accuracy_gate <= 1.0):
        raise ValueError(f"accuracy_gate must lie in [0, 1]; got {accuracy_gate}.")
    if not (0.0 <= minority_recall_floor <= 1.0):
        raise ValueError(
            f"minority_recall_floor must lie in [0, 1]; got {minority_recall_floor}."
        )

    yt, yp, names = _validate_label_arrays(y_true, y_pred, class_names)
    num_classes = len(names)
    total = int(yt.size)

    # Vectorized confusion matrix: rows = true class, cols = predicted class.
    flat_indices = yt * num_classes + yp
    cm = np.bincount(flat_indices, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )

    overall_accuracy = float(np.trace(cm) / total)
    per_class: dict[str, ClassMetric] = {}
    supported_f1s: list[float] = []
    weighted_f1_num = 0.0
    flags: list[BlindSpotFlag] = []

    for idx, name in enumerate(names):
        tp = int(cm[idx, idx])
        support = int(cm[idx, :].sum())
        predicted_pos = int(cm[:, idx].sum())
        fp = predicted_pos - tp
        fn = support - tp

        precision = float(tp / predicted_pos) if predicted_pos > 0 else 0.0
        recall = float(tp / support) if support > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )

        metric = ClassMetric(
            class_index=idx,
            class_name=name,
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
            tp=tp,
            fp=fp,
            fn=fn,
        )
        per_class[name] = metric

        if support > 0:
            supported_f1s.append(f1)
            weighted_f1_num += f1 * support

            if overall_accuracy >= accuracy_gate and recall < minority_recall_floor:
                flags.append(
                    BlindSpotFlag(
                        code=CRITICAL_BLIND_SPOT,
                        severity="CRITICAL",
                        class_name=name,
                        recall=recall,
                        f1=f1,
                        support=support,
                        message=(
                            f"Class '{name}' (support={support}) collapsed to "
                            f"recall={recall:.4f} (F1={f1:.4f}) despite headline "
                            f"accuracy={overall_accuracy:.4f} >= {accuracy_gate:.2f}."
                        ),
                    )
                )
            elif overall_accuracy >= accuracy_gate and f1 < minority_recall_floor:
                flags.append(
                    BlindSpotFlag(
                        code=MINORITY_LOW_F1,
                        severity="WARNING",
                        class_name=name,
                        recall=recall,
                        f1=f1,
                        support=support,
                        message=(
                            f"Class '{name}' (support={support}) has low F1={f1:.4f} "
                            f"(precision={precision:.4f}, recall={recall:.4f}) despite "
                            f"headline accuracy={overall_accuracy:.4f}."
                        ),
                    )
                )

    weighted_f1 = float(weighted_f1_num / total)
    macro_f1 = float(np.mean(supported_f1s)) if supported_f1s else 0.0

    if weighted_f1 - macro_f1 >= macro_gap_warning:
        flags.append(
            BlindSpotFlag(
                code=WEIGHTED_MACRO_DIVERGENCE,
                severity="WARNING",
                class_name=None,
                recall=None,
                f1=macro_f1,
                support=total,
                message=(
                    f"Weighted F1 ({weighted_f1:.4f}) exceeds Macro F1 ({macro_f1:.4f}) "
                    f"by {weighted_f1 - macro_f1:.4f}; majority classes are masking "
                    f"rare-class errors."
                ),
            )
        )

    return MulticlassAuditReport(
        total_samples=total,
        overall_accuracy=overall_accuracy,
        weighted_f1=weighted_f1,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion_matrix=cm,
        flags=tuple(flags),
    )
