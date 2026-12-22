# `ids-audit-workbench` — SecML Auditing, Calibration & Counterfactual Toolkit


<!-- gkh-badges -->
[![CI](https://github.com/Zselyka/ids-audit-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Zselyka/ids-audit-workbench/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Zselyka/ids-audit-workbench?style=flat-square&color=1F4E79)](https://github.com/Zselyka/ids-audit-workbench/releases) [![License: MIT](https://img.shields.io/badge/License-MIT-374151.svg?style=flat-square)](./LICENSE) ![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20NumPy-3776AB?style=flat-square) [![Writeup](https://img.shields.io/badge/Case%20Study-khgan.com-1F4E79?style=flat-square)](https://khgan.com/writing/deep-learning-ids-reproducibility-and-blind-spots/)

> **Companion Technical Case Study**: [Deep Learning IDS Reproducibility & Blind Spots Writeup](https://khgan.com/writing/deep-learning-ids-reproducibility-and-blind-spots/) · **Security Policy**: [`SECURITY.md`](./SECURITY.md)

A lightweight, pure-NumPy Python package distilling four defensive engineering safeguards extracted from our Deep Learning Intrusion Detection (SecML) audit—covering **SecurityBERT** & **CHCG** minority-class blind spots, the **NSL-KDD CNN-LSTM** 3-bug notebook repair, **`0.999` overconfident false-alarm calibration**, and **13-feature RFE counterfactual probing**.

## Motivation (Grounded in Empirical SecML Findings)

| Empirical Audit Finding | Operational Hazard | Safeguard in `ids_audit` |
| :--- | :--- | :--- |
| **SecurityBERT** (`98.2%` acc, `0.40` ransomware / `0.00` fingerprinting recall) & **CHCG** (`99.84%` w-acc, `0.0245` SQLi F1) | High majority-class accuracy masks catastrophic rare-attack blind spots | `audit_multiclass_predictions()` emits automatic `CRITICAL_BLIND_SPOT` flags whenever accuracy `>= 0.95` yet any class recall `< 0.50` |
| Published notebook ran `np.argmax(probs, axis=1)` on `(n, 1)` sigmoid outputs, left test-set `RFECV` leakage, and mixed 2D/3D tensors | Silent all-zero predictions across 15,625 grid runs, optimistic split leakage, and ensemble rank crashes | `check_binary_sigmoid_argmax_bug()`, `check_dataset_leakage()`, and `validate_ensemble_input_ranks()` |
| Live NSL-KDD evaluation surfaced polarized `0.999` sigmoid scores on benign false alarms (flow `#2288`) | Analysts cannot route borderline alerts because errors look indistinguishable from certainties | Pure-NumPy `fit_temperature()`, `apply_temperature()`, `expected_calibration_error()`, and 3-tier `route_soc_triage()` |
| 13-feature Decision-Tree RFE compression (`123 -> 13` features at `~1%` accuracy cost) | Need directional sanity checks proving detectors react to real DoS telemetry (`count`, `serror_rate`) | `NSL_KDD_13_FEATURES` glossary + `run_counterfactual_sweep()` returning exact verdict flip boundaries |

## Architecture

```text
ids-audit-workbench/
├── pyproject.toml              # Python >= 3.10, single runtime dep: numpy
├── ids_audit/
│   ├── __init__.py             # Public API exports
│   ├── metrics.py              # Multiclass metrics & CRITICAL_BLIND_SPOT flags
│   ├── linter.py               # (n,1) sigmoid argmax, SHA-256 leakage, 2D/3D rank guard
│   ├── calibration.py          # Pure-NumPy post-hoc temperature scaling, ECE, SOC triage
│   └── counterfactual.py       # 13-feature NSL-KDD glossary & exact flip-point sweeps
└── tests/
    └── test_ids_audit.py       # Full unit & empirical-scenario pytest suite
```

## Quick Start

### Run the Test Suite

```bash
uv run --with numpy --with pytest pytest -v tests
```

Or install in editable mode inside a local virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### Python Usage Examples

```python
import numpy as np
from ids_audit import (
    audit_multiclass_predictions,
    check_binary_sigmoid_argmax_bug,
    fit_temperature,
    apply_temperature,
    expected_calibration_error,
    route_soc_triage,
    make_default_benign_flow,
    run_counterfactual_sweep,
)

# 1. Catch aggregate-accuracy blind spots (SecurityBERT / CHCG pattern)
report = audit_multiclass_predictions(y_true, y_pred, ["Normal", "DDoS", "Ransomware", "Fingerprinting"])
if report.has_critical_blind_spot:
    print(report.format_summary())

# 2. Catch Keras Dense(1, sigmoid) np.argmax(..., axis=1) silent collapse
lint = check_binary_sigmoid_argmax_bug(np.array([[0.02], [0.99], [0.87]]))
assert lint.bug_detected is True
safe_preds = lint.recommended_preds

# 3. Calibrate overconfident logits & route SOC alerts into 3 tiers
T = fit_temperature(val_logits, y_val)
cal_probs = apply_temperature(test_logits, T)
print(f"Fitted T={T:.3f}, Calibrated ECE={expected_calibration_error(cal_probs, y_test):.4f}")
tiers = route_soc_triage(cal_probs, low_th=0.15, high_th=0.85)

# 4. Run 13-feature NSL-KDD directional counterfactual sweep
base = make_default_benign_flow()
sweep = run_counterfactual_sweep(my_dos_model.predict, base, "serror_rate", np.linspace(0.0, 1.0, 11))
print(f"Flip detected: {sweep.flip_detected} at serror_rate={sweep.flip_value} ({sweep.flip_direction})")
```
