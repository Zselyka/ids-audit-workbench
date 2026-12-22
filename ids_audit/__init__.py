"""SecML auditing, pipeline linting, post-hoc calibration, and counterfactual workbench."""

from ids_audit.calibration import (
    AUTO_BENIGN,
    HIGH_CONF_ALERT,
    HUMAN_SOC_REVIEW,
    ReliabilityBin,
    TemperatureCalibrationReport,
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    fit_temperature_report,
    reliability_diagram_bins,
    route_soc_triage,
    summarize_soc_triage,
)
from ids_audit.counterfactual import (
    BENIGN_LABEL,
    DOS_ATTACK_LABEL,
    NSL_KDD_13_FEATURES,
    NSL_KDD_13_GLOSSARY,
    CounterfactualPoint,
    CounterfactualSweepResult,
    FeatureSpec,
    make_default_benign_flow,
    run_counterfactual_sweep,
    run_joint_counterfactual_sweep,
    vectorize_flow,
)
from ids_audit.linter import (
    DatasetLeakageReport,
    EnsembleRankReport,
    ModelInputSpec,
    SigmoidArgmaxLintResult,
    check_binary_sigmoid_argmax_bug,
    check_dataset_leakage,
    validate_ensemble_input_ranks,
)
from ids_audit.metrics import (
    CRITICAL_BLIND_SPOT,
    MINORITY_LOW_F1,
    WEIGHTED_MACRO_DIVERGENCE,
    BlindSpotFlag,
    ClassMetric,
    MulticlassAuditReport,
    audit_multiclass_predictions,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # metrics
    "CRITICAL_BLIND_SPOT",
    "MINORITY_LOW_F1",
    "WEIGHTED_MACRO_DIVERGENCE",
    "BlindSpotFlag",
    "ClassMetric",
    "MulticlassAuditReport",
    "audit_multiclass_predictions",
    # linter
    "DatasetLeakageReport",
    "EnsembleRankReport",
    "ModelInputSpec",
    "SigmoidArgmaxLintResult",
    "check_binary_sigmoid_argmax_bug",
    "check_dataset_leakage",
    "validate_ensemble_input_ranks",
    # calibration
    "AUTO_BENIGN",
    "HUMAN_SOC_REVIEW",
    "HIGH_CONF_ALERT",
    "ReliabilityBin",
    "TemperatureCalibrationReport",
    "apply_temperature",
    "expected_calibration_error",
    "fit_temperature",
    "fit_temperature_report",
    "reliability_diagram_bins",
    "route_soc_triage",
    "summarize_soc_triage",
    # counterfactual
    "BENIGN_LABEL",
    "DOS_ATTACK_LABEL",
    "NSL_KDD_13_FEATURES",
    "NSL_KDD_13_GLOSSARY",
    "CounterfactualPoint",
    "CounterfactualSweepResult",
    "FeatureSpec",
    "make_default_benign_flow",
    "run_counterfactual_sweep",
    "run_joint_counterfactual_sweep",
    "vectorize_flow",
]
