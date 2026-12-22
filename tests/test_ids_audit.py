"""Comprehensive unit and scenario tests for ids-audit-workbench."""

from __future__ import annotations

import numpy as np
import pytest

from ids_audit import (
    AUTO_BENIGN,
    BENIGN_LABEL,
    CRITICAL_BLIND_SPOT,
    DOS_ATTACK_LABEL,
    HIGH_CONF_ALERT,
    HUMAN_SOC_REVIEW,
    NSL_KDD_13_FEATURES,
    NSL_KDD_13_GLOSSARY,
    WEIGHTED_MACRO_DIVERGENCE,
    ModelInputSpec,
    apply_temperature,
    audit_multiclass_predictions,
    check_binary_sigmoid_argmax_bug,
    check_dataset_leakage,
    expected_calibration_error,
    fit_temperature,
    fit_temperature_report,
    make_default_benign_flow,
    reliability_diagram_bins,
    route_soc_triage,
    run_counterfactual_sweep,
    run_joint_counterfactual_sweep,
    summarize_soc_triage,
    validate_ensemble_input_ranks,
    vectorize_flow,
)


# ---------------------------------------------------------------------------
# 1. Multiclass Audit & Minority-Class Blind-Spot Detection (metrics.py)
# ---------------------------------------------------------------------------


def test_securitybert_minority_class_collapse_flags_critical_blind_spots() -> None:
    """Reproduce SecurityBERT-like skew: >98% accuracy hiding 0.40 ransomware & 0.00 fingerprinting recall."""
    class_names = ["Normal", "DDoS", "Ransomware", "Fingerprinting"]

    # Majority Normal (9,500), moderate DDoS (400), rare Ransomware (50), rare Fingerprinting (50)
    y_true = np.concatenate(
        [
            np.zeros(9500, dtype=int),
            np.ones(400, dtype=int),
            np.full(50, 2, dtype=int),
            np.full(50, 3, dtype=int),
        ]
    )
    y_pred = y_true.copy()

    # Ransomware: only 20 / 50 recalled (0.40 recall), 30 missed as Normal
    y_pred[9900:9930] = 0
    # Fingerprinting: 0 / 50 recalled (0.00 recall), all 50 missed as Normal
    y_pred[9950:10000] = 0

    report = audit_multiclass_predictions(y_true, y_pred, class_names)

    assert report.total_samples == 10000
    assert report.overall_accuracy == pytest.approx(0.9920, abs=1e-6)
    assert report.weighted_f1 > 0.985
    assert report.macro_f1 < 0.70

    assert report.per_class["Ransomware"].recall == pytest.approx(0.40, abs=1e-6)
    assert report.per_class["Fingerprinting"].recall == pytest.approx(0.00, abs=1e-6)
    assert report.has_critical_blind_spot is True
    assert set(report.critical_classes) == {"Ransomware", "Fingerprinting"}

    flag_codes = {flag.code for flag in report.flags}
    assert CRITICAL_BLIND_SPOT in flag_codes
    assert WEIGHTED_MACRO_DIVERGENCE in flag_codes
    assert "Ransomware" in report.format_summary()
    assert report.to_dict()["has_critical_blind_spot"] is True


def test_chcg_sqli_collapse_triggers_critical_blind_spot() -> None:
    """Reproduce CHCG-like raw-PCAP skew: >99.5% accuracy masking near-zero SQLi detection."""
    class_names = ["Benign", "PortScan", "SQL_Injection"]
    y_true = np.concatenate(
        [
            np.zeros(9800, dtype=int),
            np.ones(169, dtype=int),
            np.full(31, 2, dtype=int),  # Exact CIC-IDS2017 SQLi support = 31
        ]
    )
    y_pred = y_true.copy()
    # Only 1 of 31 SQLi caught + 19 benign flows misclassified as SQLi -> F1 ~ 0.039, recall ~ 0.032
    y_pred[9969:9999] = 0
    y_pred[0:19] = 2

    report = audit_multiclass_predictions(y_true, y_pred, class_names)

    assert report.overall_accuracy >= 0.99
    assert report.per_class["SQL_Injection"].recall == pytest.approx(1 / 31, abs=1e-4)
    assert report.per_class["SQL_Injection"].f1 < 0.05
    assert report.critical_classes == ["SQL_Injection"]


def test_balanced_healthy_detector_raises_no_blind_spot_flags() -> None:
    """A genuinely balanced high-recall classifier should pass cleanly with zero flags."""
    class_names = ["Normal", "DoS", "Probe", "R2L"]
    y_true = np.repeat(np.arange(4), 250)
    y_pred = y_true.copy()
    # Introduce tiny symmetric errors (96% per-class recall everywhere)
    for cls in range(4):
        start = cls * 250
        y_pred[start : start + 10] = (cls + 1) % 4

    report = audit_multiclass_predictions(y_true, y_pred, class_names)

    assert report.overall_accuracy == pytest.approx(0.96, abs=1e-6)
    assert report.has_critical_blind_spot is False
    assert report.flags == ()
    assert report.weighted_f1 == pytest.approx(report.macro_f1, abs=1e-6)


def test_absent_class_with_zero_support_is_not_falsely_flagged() -> None:
    """A declared class absent from an evaluation batch (support=0) must not false-flag."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = y_true.copy()
    report = audit_multiclass_predictions(
        y_true, y_pred, class_names=["Normal", "DoS", "AbsentClass"]
    )
    assert report.per_class["AbsentClass"].support == 0
    assert report.has_critical_blind_spot is False
    assert report.macro_f1 == pytest.approx(1.0)


def test_audit_multiclass_input_validation() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        audit_multiclass_predictions([0, 1], [0, 1, 0])
    with pytest.raises(ValueError, match="out of bounds"):
        audit_multiclass_predictions([0, 2], [0, 2], class_names=["A", "B"])
    with pytest.raises(TypeError, match="integer dtypes"):
        audit_multiclass_predictions([0.0, 1.0], [0.0, 1.0])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Pipeline Hygiene Linters (linter.py)
# ---------------------------------------------------------------------------


def test_check_binary_sigmoid_argmax_bug_catches_n_by_1_collapse() -> None:
    """Directly catch Keras Dense(1, sigmoid) (n, 1) outputs broken by np.argmax(..., axis=1)."""
    probs_n_by_1 = np.array([[0.01], [0.99], [0.87], [0.12], [0.999], [0.49]])
    result = check_binary_sigmoid_argmax_bug(probs_n_by_1, threshold=0.5)

    assert result.bug_detected is True
    assert result.input_shape == (6, 1)
    assert result.argmax_unique_classes == (0,)
    assert result.threshold_positive_count == 3
    assert result.silently_dropped_positives == 3
    np.testing.assert_array_equal(result.recommended_preds, np.array([0, 1, 1, 0, 1, 0]))
    assert "collapses 100%" in result.message


def test_check_binary_sigmoid_argmax_bug_passes_softmax_and_1d() -> None:
    """Two-column softmax (n, 2) and 1D vectors must not trigger the (n, 1) argmax bug."""
    probs_softmax = np.array([[0.95, 0.05], [0.10, 0.90], [0.30, 0.70]])
    res_soft = check_binary_sigmoid_argmax_bug(probs_softmax)
    assert res_soft.bug_detected is False
    np.testing.assert_array_equal(res_soft.recommended_preds, np.array([0, 1, 1]))

    probs_1d = np.array([0.05, 0.90, 0.70])
    res_1d = check_binary_sigmoid_argmax_bug(probs_1d)
    assert res_1d.bug_detected is False
    np.testing.assert_array_equal(res_1d.recommended_preds, np.array([0, 1, 1]))


def test_check_binary_sigmoid_argmax_rejects_raw_logits() -> None:
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        check_binary_sigmoid_argmax_bug(np.array([[-2.5], [4.1]]))


def test_check_dataset_leakage_catches_exact_and_signed_zero_overlap() -> None:
    """Detect exact train/test row duplicates including -0.0/+0.0 canonicalization."""
    train = np.array(
        [
            [1.0, 0.0, 320.0],
            [2.0, -0.0, 512.0],
            [3.0, 1.0, 1024.0],
            [4.0, 0.5, 64.0],
        ]
    )
    test = np.array(
        [
            [9.0, 0.1, 128.0],
            [2.0, 0.0, 512.0],  # Exact leak matching train row 1 (-0.0 == +0.0)
            [3.0, 1.0, 1024.0],  # Exact leak matching train row 2
            [8.0, 0.2, 256.0],
        ]
    )
    report = check_dataset_leakage(train, test)

    assert report.leakage_detected is True
    assert report.leaked_unique_rows == 2
    assert report.leaked_test_indices == (1, 2)
    assert report.leaked_train_indices == (1, 2)
    assert report.leakage_rate_test == pytest.approx(0.50)


def test_check_dataset_leakage_clean_disjoint_splits() -> None:
    train = np.array([[1.0, 2.0], [3.0, 4.0]])
    test = np.array([[5.0, 6.0], [7.0, 8.0]])
    report = check_dataset_leakage(train, test)

    assert report.leakage_detected is False
    assert report.leaked_unique_rows == 0
    assert report.leakage_rate_test == 0.0


def test_validate_ensemble_input_ranks_guards_mixed_2d_and_3d_models() -> None:
    """Guard ANN (2D) + CNN-LSTM / BiGRU (3D) heterogeneous ensemble inputs."""
    X_2d = np.zeros((128, 13), dtype=np.float64)
    X_3d = X_2d.reshape(128, 13, 1)
    specs = [
        ModelInputSpec(name="ANN", expected_rank=2, expected_features=13),
        ModelInputSpec(name="CNN-LSTM", expected_rank=3, expected_timesteps=13, expected_features=1),
        ModelInputSpec(name="BiGRU", expected_rank=3, expected_timesteps=13, expected_features=1),
    ]

    ok_report = validate_ensemble_input_ranks(specs, X_2d, X_3d, raise_on_error=True)
    assert ok_report.valid is True
    assert ok_report.batch_size == 128
    assert ok_report.dispatch_map == {"ANN": "X_2d", "CNN-LSTM": "X_3d", "BiGRU": "X_3d"}

    # Mismatched batch size & rank errors must be caught cleanly
    bad_X_3d = np.zeros((64, 13, 1), dtype=np.float64)
    bad_report = validate_ensemble_input_ranks({"ANN": 2, "CNN-LSTM": 3}, X_2d, bad_X_3d)
    assert bad_report.valid is False
    assert any("Batch size mismatch" in err for err in bad_report.errors)

    with pytest.raises(ValueError, match="rank validation failed"):
        validate_ensemble_input_ranks({"ANN": 2, "CNN-LSTM": 3}, X_3d, X_2d, raise_on_error=True)


# ---------------------------------------------------------------------------
# 3. Temperature Scaling, ECE & SOC Triage (calibration.py)
# ---------------------------------------------------------------------------


def test_temperature_scaling_reduces_ece_on_overconfident_binary_logits() -> None:
    """Prove pure-NumPy temperature scaling rescues polarized ~0.999 overconfident logits."""
    rng = np.random.default_rng(42)
    n = 2000

    # Generate true calibrated log-odds z_true, then over-amplify by 6.5x (neural overconfidence)
    z_true = rng.normal(0.0, 1.5, size=n)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y_true = (rng.uniform(0.0, 1.0, size=n) < p_true).astype(int)

    overconfident_logits = 6.5 * z_true
    raw_probs = apply_temperature(overconfident_logits, 1.0)
    ece_raw = expected_calibration_error(raw_probs, y_true, n_bins=15)

    T = fit_temperature(overconfident_logits, y_true)
    cal_probs = apply_temperature(overconfident_logits, T)
    ece_cal = expected_calibration_error(cal_probs, y_true, n_bins=15)

    report = fit_temperature_report(overconfident_logits, y_true, n_bins=15)

    # Optimal temperature should recover ~6.5 and slash both NLL and ECE
    assert 5.0 < T < 8.5
    assert report.nll_after < report.nll_before
    assert ece_raw > 0.10
    assert ece_cal < 0.03
    assert ece_cal < ece_raw * 0.25

    # Verify reliability bins partition every sample cleanly
    bins = reliability_diagram_bins(cal_probs, y_true, n_bins=15)
    assert sum(b.count for b in bins) == n


def test_temperature_scaling_multiclass_overconfidence() -> None:
    """Verify pure-NumPy temperature scaling also calibrates multiclass softmax logits."""
    rng = np.random.default_rng(7)
    n, num_classes = 1500, 4
    true_logits = rng.normal(0.0, 1.2, size=(n, num_classes))
    shifted = true_logits - true_logits.max(axis=1, keepdims=True)
    true_probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    cdf = np.cumsum(true_probs, axis=1)
    u = rng.uniform(0.0, 1.0, size=(n, 1))
    y_true = (u > cdf).sum(axis=1).astype(int)
    y_true = np.clip(y_true, 0, num_classes - 1)

    overconfident_logits = 4.5 * true_logits
    report = fit_temperature_report(overconfident_logits, y_true, n_bins=15)

    assert 3.5 < report.temperature < 5.5
    assert report.nll_after < report.nll_before
    assert report.ece_after < report.ece_before * 0.25


def test_soc_triage_routes_calibrated_false_alarm_to_human_review() -> None:
    """Show how calibration moves a 0.999 false-alarm logit into HUMAN_SOC_REVIEW."""
    # Benign flow #2288 misclassified with raw logit = +6.91 -> sigmoid = 0.9990
    false_alarm_logit = np.array([6.91])
    raw_prob = float(apply_temperature(false_alarm_logit, 1.0)[0])
    assert raw_prob == pytest.approx(0.9990, abs=1e-3)
    assert route_soc_triage(raw_prob) == HIGH_CONF_ALERT

    # After post-hoc temperature scaling with T = 6.5, attack probability softens to ~0.74
    calibrated_prob = float(apply_temperature(false_alarm_logit, 6.5)[0])
    assert 0.15 <= calibrated_prob < 0.85
    assert route_soc_triage(calibrated_prob) == HUMAN_SOC_REVIEW

    batch = np.array([0.02, 0.149, 0.15, 0.62, 0.849, 0.85, 0.99])
    decisions = route_soc_triage(batch, low_th=0.15, high_th=0.85)
    assert decisions == [
        AUTO_BENIGN,
        AUTO_BENIGN,
        HUMAN_SOC_REVIEW,
        HUMAN_SOC_REVIEW,
        HUMAN_SOC_REVIEW,
        HIGH_CONF_ALERT,
        HIGH_CONF_ALERT,
    ]
    assert summarize_soc_triage(decisions) == {
        AUTO_BENIGN: 2,
        HUMAN_SOC_REVIEW: 3,
        HIGH_CONF_ALERT: 2,
    }


# ---------------------------------------------------------------------------
# 4. 13-Feature NSL-KDD RFE Counterfactual Engine (counterfactual.py)
# ---------------------------------------------------------------------------


def _synthetic_dos_detector(X: np.ndarray) -> np.ndarray:
    """Smooth DoS surrogate model responsive to count, serror_rate, and flag_S0."""
    idx_count = NSL_KDD_13_FEATURES.index("count")
    idx_serror = NSL_KDD_13_FEATURES.index("serror_rate")
    idx_flag = NSL_KDD_13_FEATURES.index("flag_S0")
    idx_logged_in = NSL_KDD_13_FEATURES.index("logged_in")

    logit = (
        -3.5
        + 0.035 * X[:, idx_count]
        + 5.2 * X[:, idx_serror]
        + 2.5 * X[:, idx_flag]
        - 1.2 * X[:, idx_logged_in]
    )
    return 1.0 / (1.0 + np.exp(-logit))


def test_nsl_kdd_13_features_glossary_completeness() -> None:
    assert len(NSL_KDD_13_FEATURES) == 13
    assert set(NSL_KDD_13_FEATURES) == set(NSL_KDD_13_GLOSSARY.keys())
    assert "count" in NSL_KDD_13_GLOSSARY
    assert "serror_rate" in NSL_KDD_13_GLOSSARY
    for feat in NSL_KDD_13_FEATURES:
        spec = NSL_KDD_13_GLOSSARY[feat]
        assert spec.name == feat
        assert len(spec.description) > 15
        assert len(spec.dos_direction) > 10

    vec = vectorize_flow(make_default_benign_flow())
    assert vec.shape == (13,)


def test_counterfactual_sweep_count_and_serror_rate_flip_benign_to_dos() -> None:
    """Raising 'count' or 'serror_rate' cleanly flips Benign -> DoS Attack at exact boundary."""
    base_flow = make_default_benign_flow()
    original_snapshot = dict(base_flow)

    # Sweep count from 0 to 300 in steps of 25: threshold crossing at logit = 0 => count = 4.7/0.035 = 134.3
    count_grid = list(range(0, 301, 25))
    res_count = run_counterfactual_sweep(
        _synthetic_dos_detector, base_flow, "count", count_grid, threshold=0.5
    )

    assert base_flow == original_snapshot  # Must never mutate caller's flow
    assert res_count.base_label == BENIGN_LABEL
    assert res_count.flip_detected is True
    assert res_count.flip_value == pytest.approx(150.0)
    assert res_count.flip_label == DOS_ATTACK_LABEL
    assert res_count.flip_direction == f"{BENIGN_LABEL} -> {DOS_ATTACK_LABEL}"
    assert res_count.flip_probability is not None and res_count.flip_probability >= 0.5
    assert len(res_count.points) == len(count_grid)

    # Sweep serror_rate from 0.0 to 1.0 in steps of 0.1: logit=0 at serror_rate = (4.7 - 0.14)/5.2 = 0.8769
    serror_grid = [round(i * 0.1, 1) for i in range(11)]
    res_serror = run_counterfactual_sweep(
        _synthetic_dos_detector, base_flow, "serror_rate", serror_grid, threshold=0.5
    )
    assert res_serror.base_label == BENIGN_LABEL
    assert res_serror.flip_detected is True
    assert res_serror.flip_value == pytest.approx(0.9)
    assert res_serror.flip_direction == f"{BENIGN_LABEL} -> {DOS_ATTACK_LABEL}"


def test_joint_counterfactual_sweep_count_plus_serror_rate() -> None:
    """Simultaneous moderate count + serror_rate elevation flips verdict earlier than either alone."""
    base_flow = make_default_benign_flow()
    overrides = [
        {"count": 10.0, "serror_rate": 0.0},
        {"count": 60.0, "serror_rate": 0.4},
        {"count": 100.0, "serror_rate": 0.8},
    ]
    results = run_joint_counterfactual_sweep(_synthetic_dos_detector, base_flow, overrides)
    labels = [label for _, _, label in results]
    assert labels == [BENIGN_LABEL, BENIGN_LABEL, DOS_ATTACK_LABEL]


def test_counterfactual_validation_errors() -> None:
    base_flow = make_default_benign_flow()
    with pytest.raises(ValueError, match="Unknown NSL-KDD RFE feature"):
        run_counterfactual_sweep(_synthetic_dos_detector, base_flow, "not_a_feature", [1.0])

    incomplete = dict(base_flow)
    del incomplete["count"]
    with pytest.raises(KeyError, match="count"):
        vectorize_flow(incomplete)


def test_edge_cases_boundary_temperatures_and_no_flip_sweep() -> None:
    """Verify boundary clamping on separable/inverted logits, rounding leakage, and no-flip sweeps."""
    # Perfectly separable logits clamp cleanly to t_min without NaN/divergence
    sep_logits = np.array([-4.0, -3.0, 3.0, 4.0])
    sep_y = np.array([0, 0, 1, 1])
    t_sep = fit_temperature(sep_logits, sep_y, t_min=0.1, t_max=10.0)
    assert t_sep == pytest.approx(0.1)

    # Anti-correlated logits clamp cleanly to t_max
    inv_y = np.array([1, 1, 0, 0])
    t_inv = fit_temperature(sep_logits, inv_y, t_min=0.1, t_max=10.0)
    assert t_inv == pytest.approx(10.0)

    # (n, 1) all-benign batch is still flagged structurally as an argmax shape bug
    all_low = np.array([[0.05], [0.10], [0.20]])
    lint = check_binary_sigmoid_argmax_bug(all_low)
    assert lint.bug_detected is True
    assert lint.silently_dropped_positives == 0

    # Rounding tolerance catches near-identical float rows when round_decimals is set
    leak = check_dataset_leakage(
        [[1.00001, "tcp"]],
        [[1.00002, "tcp"]],
        round_decimals=4,
    )
    assert leak.leakage_detected is True

    # Narrow sweep producing no verdict flip reports flip_detected=False cleanly
    base = make_default_benign_flow()
    no_flip = run_counterfactual_sweep(_synthetic_dos_detector, base, "count", [1.0, 5.0, 10.0])
    assert no_flip.flip_detected is False
    assert no_flip.flip_value is None
    assert no_flip.flip_direction is None

