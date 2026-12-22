"""13-feature NSL-KDD RFE glossary and directional counterfactual sweep engine.

Operationalizes Tab 2 of the DLI interactive counterfactual diagnostic workbench:
auditing whether an intrusion detector responds directionally and monotonically
when DoS-associated traffic indicators (such as ``count`` and ``serror_rate``)
are perturbed on an otherwise benign network flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

BENIGN_LABEL = "BENIGN"
DOS_ATTACK_LABEL = "DOS_ATTACK"


@dataclass(frozen=True)
class FeatureSpec:
    """Human-readable specification for one NSL-KDD RFE traffic feature."""

    name: str
    category: str
    value_type: str
    typical_benign_range: str
    dos_direction: str
    description: str


NSL_KDD_13_GLOSSARY: dict[str, FeatureSpec] = {
    "src_bytes": FeatureSpec(
        name="src_bytes",
        category="basic",
        value_type="continuous",
        typical_benign_range="200 – 5,000 bytes (interactive HTTP/TCP)",
        dos_direction="Drops to 0 on SYN floods; spikes on Smurf/amplification floods",
        description="Number of data bytes sent from source host to destination host.",
    ),
    "dst_bytes": FeatureSpec(
        name="dst_bytes",
        category="basic",
        value_type="continuous",
        typical_benign_range="500 – 30,000 bytes (server responses)",
        dos_direction="Drops to 0 during half-open SYN flood DoS attacks",
        description="Number of data bytes sent from destination host back to source.",
    ),
    "logged_in": FeatureSpec(
        name="logged_in",
        category="content",
        value_type="binary {0, 1}",
        typical_benign_range="1 (authenticated session established)",
        dos_direction="Drops to 0 when attack traffic never completes handshake/login",
        description="1 if the connection successfully logged into the service, else 0.",
    ),
    "count": FeatureSpec(
        name="count",
        category="time_traffic",
        value_type="integer >= 0",
        typical_benign_range="1 – 20 connections / 2s window",
        dos_direction="Rises sharply (100 – 511) during volumetric DoS bursts",
        description=(
            "Number of connections to the same destination host as the current "
            "connection within the past two seconds."
        ),
    ),
    "serror_rate": FeatureSpec(
        name="serror_rate",
        category="time_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.00 – 0.05",
        dos_direction="Rises toward 1.00 during TCP SYN-flood (Neptune) attacks",
        description=(
            "Fraction of connections counted in 'count' that exhibited TCP SYN "
            "handshake errors (S0/S1/S2/S3)."
        ),
    ),
    "srv_serror_rate": FeatureSpec(
        name="srv_serror_rate",
        category="time_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.00 – 0.05",
        dos_direction="Rises toward 1.00 when a single target service is SYN-flooded",
        description=(
            "Fraction of connections to the same service in the past two seconds "
            "that exhibited TCP SYN errors."
        ),
    ),
    "same_srv_rate": FeatureSpec(
        name="same_srv_rate",
        category="time_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.80 – 1.00",
        dos_direction="Drops sharply during multi-port DoS/sweep saturation",
        description="Fraction of 'count' connections targeting the same destination service.",
    ),
    "diff_srv_rate": FeatureSpec(
        name="diff_srv_rate",
        category="time_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.00 – 0.10",
        dos_direction="Increases when flood traffic sprays across multiple destination ports",
        description="Fraction of 'count' connections targeting different destination services.",
    ),
    "dst_host_srv_count": FeatureSpec(
        name="dst_host_srv_count",
        category="host_traffic",
        value_type="integer [0, 255]",
        typical_benign_range="10 – 255 (normal popular services)",
        dos_direction="Collapses toward 1 – 20 on spoofed/sprayed DoS probes",
        description=(
            "Number of recent connections (last 100 host connections) sharing the "
            "same destination host and service."
        ),
    ),
    "dst_host_same_srv_rate": FeatureSpec(
        name="dst_host_same_srv_rate",
        category="host_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.75 – 1.00",
        dos_direction="Drops when host traffic fragments across anomalous services",
        description="Fraction of recent connections to the destination host using the same service.",
    ),
    "dst_host_serror_rate": FeatureSpec(
        name="dst_host_serror_rate",
        category="host_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.00 – 0.05",
        dos_direction="Rises toward 1.00 under sustained host-level SYN exhaustion",
        description=(
            "Fraction of recent connections to the destination host exhibiting "
            "TCP SYN errors."
        ),
    ),
    "dst_host_srv_serror_rate": FeatureSpec(
        name="dst_host_srv_serror_rate",
        category="host_traffic",
        value_type="ratio [0.0, 1.0]",
        typical_benign_range="0.00 – 0.05",
        dos_direction="Rises toward 1.00 under service-targeted SYN exhaustion",
        description=(
            "Fraction of recent connections to the same destination host and "
            "service exhibiting TCP SYN errors."
        ),
    ),
    "flag_S0": FeatureSpec(
        name="flag_S0",
        category="one_hot_flag",
        value_type="binary {0, 1}",
        typical_benign_range="0 (completed SF handshake)",
        dos_direction="Flips to 1 when SYN packets receive zero reply (classic Neptune DoS)",
        description=(
            "One-hot indicator for connection status flag S0 (connection attempt "
            "seen, no reply received)."
        ),
    ),
}

NSL_KDD_13_FEATURES: tuple[str, ...] = tuple(NSL_KDD_13_GLOSSARY.keys())


@dataclass(frozen=True)
class CounterfactualPoint:
    """Single evaluated step along a feature counterfactual sweep."""

    value: float
    probability: float
    predicted_class: int
    predicted_label: str


@dataclass(frozen=True)
class CounterfactualSweepResult:
    """Structured audit trace from perturbing one NSL-KDD feature on a base flow."""

    feature_name: str
    feature_spec: FeatureSpec
    threshold: float
    base_value: float
    base_probability: float
    base_class: int
    base_label: str
    flip_detected: bool
    flip_index: int | None
    flip_value: float | None
    flip_probability: float | None
    flip_class: int | None
    flip_label: str | None
    flip_direction: str | None
    points: tuple[CounterfactualPoint, ...]


def make_default_benign_flow() -> dict[str, float]:
    """Return a realistic benign HTTP/TCP session across all 13 RFE features."""
    return {
        "src_bytes": 320.0,
        "dst_bytes": 4200.0,
        "logged_in": 1.0,
        "count": 4.0,
        "serror_rate": 0.0,
        "srv_serror_rate": 0.0,
        "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0,
        "dst_host_srv_count": 210.0,
        "dst_host_same_srv_rate": 0.96,
        "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0,
        "flag_S0": 0.0,
    }


def vectorize_flow(flow: Mapping[str, float]) -> np.ndarray:
    """Convert a 13-feature flow mapping into an ordered ``float64`` vector of shape ``(13,)``."""
    missing = [feat for feat in NSL_KDD_13_FEATURES if feat not in flow]
    if missing:
        raise KeyError(
            f"Flow is missing required NSL-KDD RFE feature(s): {', '.join(missing)}."
        )
    unknown = [feat for feat in flow if feat not in NSL_KDD_13_GLOSSARY]
    if unknown:
        raise ValueError(
            f"Flow contains unrecognized feature(s): {', '.join(sorted(unknown))}."
        )

    vec = np.array([float(flow[feat]) for feat in NSL_KDD_13_FEATURES], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError("All flow feature values must be finite numbers.")
    return vec


def _label_from_class(cls: int) -> str:
    return DOS_ATTACK_LABEL if cls == 1 else BENIGN_LABEL


def _score_matrix(
    predict_fn: Callable[[np.ndarray], np.ndarray | Sequence[float]],
    X: np.ndarray,
) -> np.ndarray:
    """Invoke predict_fn on shape (m, 13) and return validated 1D attack probabilities."""
    raw = np.asarray(predict_fn(X), dtype=np.float64)
    if raw.ndim == 2 and raw.shape[1] == 1:
        probs = raw.ravel()
    elif raw.ndim == 2 and raw.shape[1] == 2:
        probs = raw[:, 1]
    elif raw.ndim == 1:
        probs = raw
    else:
        raise ValueError(
            f"predict_fn returned unsupported shape {raw.shape}; "
            "expected (m,), (m, 1), or (m, 2)."
        )
    if probs.shape[0] != X.shape[0]:
        raise ValueError(
            f"predict_fn returned {probs.shape[0]} scores for {X.shape[0]} flows."
        )
    if not np.all(np.isfinite(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("predict_fn must return finite probabilities in [0.0, 1.0].")
    return probs


def run_counterfactual_sweep(
    predict_fn: Callable[[np.ndarray], np.ndarray | Sequence[float]],
    base_flow: Mapping[str, float],
    feature_name: str,
    values: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
) -> CounterfactualSweepResult:
    """Sweep one NSL-KDD RFE feature and locate the exact verdict flip point.

    Leaves ``base_flow`` untouched, evaluates the baseline flow plus every
    candidate feature value in a single vectorized batch call to ``predict_fn``,
    and returns the exact first value where the predicted verdict flips (e.g.,
    ``BENIGN -> DOS_ATTACK`` as ``count`` or ``serror_rate`` increases).

    Args:
        predict_fn: Callable taking a ``(m, 13)`` NumPy matrix ordered by
            ``NSL_KDD_13_FEATURES`` and returning attack probabilities in ``[0, 1]``.
        base_flow: Mapping containing all 13 NSL-KDD RFE feature values.
        feature_name: Name of the feature in ``NSL_KDD_13_FEATURES`` to perturb.
        values: Ordered sequence of counterfactual values to evaluate.
        threshold: Probability cutoff separating ``BENIGN`` (``< threshold``)
            from ``DOS_ATTACK`` (``>= threshold``).

    Returns:
        A ``CounterfactualSweepResult`` with the exact flip point and full curve.
    """
    if feature_name not in NSL_KDD_13_GLOSSARY:
        raise ValueError(
            f"Unknown NSL-KDD RFE feature '{feature_name}'. "
            f"Expected one of: {', '.join(NSL_KDD_13_FEATURES)}."
        )
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1]; got {threshold}.")

    sweep_vals = [float(v) for v in values]
    if not sweep_vals:
        raise ValueError("values must contain at least one sweep point.")
    if not all(np.isfinite(v) for v in sweep_vals):
        raise ValueError("All sweep values must be finite numbers.")

    base_vec = vectorize_flow(base_flow)
    feat_idx = NSL_KDD_13_FEATURES.index(feature_name)

    # Row 0 is the untouched baseline; rows 1..m are the counterfactual sweep points.
    batch = np.repeat(base_vec[None, :], len(sweep_vals) + 1, axis=0)
    for row_idx, val in enumerate(sweep_vals, start=1):
        batch[row_idx, feat_idx] = val

    probs = _score_matrix(predict_fn, batch)
    base_prob = float(probs[0])
    base_class = int(base_prob >= threshold)
    base_label = _label_from_class(base_class)

    points: list[CounterfactualPoint] = []
    flip_index: int | None = None
    flip_value: float | None = None
    flip_prob: float | None = None
    flip_class: int | None = None
    flip_label: str | None = None
    flip_direction: str | None = None

    for idx, (val, prob_raw) in enumerate(zip(sweep_vals, probs[1:])):
        prob = float(prob_raw)
        pred_cls = int(prob >= threshold)
        pred_lbl = _label_from_class(pred_cls)
        points.append(
            CounterfactualPoint(
                value=val,
                probability=prob,
                predicted_class=pred_cls,
                predicted_label=pred_lbl,
            )
        )
        if flip_index is None and pred_cls != base_class:
            flip_index = idx
            flip_value = val
            flip_prob = prob
            flip_class = pred_cls
            flip_label = pred_lbl
            flip_direction = f"{base_label} -> {pred_lbl}"

    return CounterfactualSweepResult(
        feature_name=feature_name,
        feature_spec=NSL_KDD_13_GLOSSARY[feature_name],
        threshold=threshold,
        base_value=float(base_vec[feat_idx]),
        base_probability=base_prob,
        base_class=base_class,
        base_label=base_label,
        flip_detected=flip_index is not None,
        flip_index=flip_index,
        flip_value=flip_value,
        flip_probability=flip_prob,
        flip_class=flip_class,
        flip_label=flip_label,
        flip_direction=flip_direction,
        points=tuple(points),
    )


def run_joint_counterfactual_sweep(
    predict_fn: Callable[[np.ndarray], np.ndarray | Sequence[float]],
    base_flow: Mapping[str, float],
    feature_overrides: Sequence[Mapping[str, float]],
    *,
    threshold: float = 0.5,
) -> list[tuple[dict[str, float], float, str]]:
    """Evaluate simultaneous multi-feature perturbations (e.g., ``count`` + ``serror_rate``)."""
    if not feature_overrides:
        raise ValueError("feature_overrides must contain at least one override dict.")
    base_vec = vectorize_flow(base_flow)

    batch = np.repeat(base_vec[None, :], len(feature_overrides), axis=0)
    normalized_overrides: list[dict[str, float]] = []
    for row_idx, override in enumerate(feature_overrides):
        clean: dict[str, float] = {}
        for feat, val in override.items():
            if feat not in NSL_KDD_13_GLOSSARY:
                raise ValueError(f"Unknown NSL-KDD RFE feature '{feat}'.")
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError(f"Override value for '{feat}' must be finite.")
            batch[row_idx, NSL_KDD_13_FEATURES.index(feat)] = fval
            clean[feat] = fval
        normalized_overrides.append(clean)

    probs = _score_matrix(predict_fn, batch)
    return [
        (override, float(prob), _label_from_class(int(prob >= threshold)))
        for override, prob in zip(normalized_overrides, probs)
    ]
