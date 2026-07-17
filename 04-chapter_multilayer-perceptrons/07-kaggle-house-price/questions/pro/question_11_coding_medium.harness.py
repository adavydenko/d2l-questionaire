# HARNESS for: question_11_coding_medium.md (same folder)
# QUESTION-SHA256: 1dfc8a1264b0dbe3db03508b7a6a4fcdfb28bab82d9f20e9202c0432e9fe7734
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 07-kaggle-house-price / pro / question_11_coding_medium
Verifies: ensemble prediction functions run correctly and produce expected outputs.
No specific numeric values are claimed in the answer key, so we verify:
  1. ensemble_predict with 'average', 'median', 'weighted' methods runs without error
  2. weighted_ensemble_predict runs without error
  3. ensemble_predict_with_uncertainty runs without error
  4. Outputs have correct shapes
  5. Log-scale conversion: predictions > 0 (exp of log values)
  6. Weighted ensemble with unequal weights differs from simple average
  7. The 'weighted' method with equal weights matches simple average
  8. Assertion error raised when model/weight lengths mismatch
"""

import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

# ---- Build some dummy models ----
def make_simple_model(in_features=5, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(in_features, 10),
        nn.ReLU(),
        nn.Linear(10, 1)
    )
    return model

NUM_FEATURES = 5
NUM_TEST = 20
NUM_MODELS = 5

models = [make_simple_model(NUM_FEATURES, seed=i) for i in range(NUM_MODELS)]

# Test data (log-scale-like values, similar to log house prices)
X_test_np = np.random.randn(NUM_TEST, NUM_FEATURES).astype(np.float32)

# ---- Paste the answer key functions ----

def ensemble_predict(models, X_test, method='average'):
    if isinstance(X_test, np.ndarray):
        X_test_tensor = torch.FloatTensor(X_test)
    else:
        X_test_tensor = X_test

    all_predictions = []

    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(X_test_tensor)
            all_predictions.append(pred.numpy().flatten())

    all_predictions = np.array(all_predictions)

    if method == 'average':
        log_predictions = np.mean(all_predictions, axis=0)
    elif method == 'median':
        log_predictions = np.median(all_predictions, axis=0)
    elif method == 'weighted':
        weights = np.ones(len(models)) / len(models)
        log_predictions = np.average(all_predictions, axis=0, weights=weights)
    else:
        raise ValueError(f"Unknown ensemble method: {method}")

    predictions = np.exp(log_predictions)

    return predictions


def weighted_ensemble_predict(models, model_weights, X_test):
    assert len(models) == len(model_weights), "Number of models must match number of weights"

    weights = np.array(model_weights)
    weights = weights / np.sum(weights)

    if isinstance(X_test, np.ndarray):
        X_test_tensor = torch.FloatTensor(X_test)
    else:
        X_test_tensor = X_test

    weighted_sum = None

    for model, weight in zip(models, weights):
        model.eval()
        with torch.no_grad():
            pred = model(X_test_tensor).numpy().flatten()

            if weighted_sum is None:
                weighted_sum = weight * pred
            else:
                weighted_sum += weight * pred

    predictions = np.exp(weighted_sum)

    return predictions


def ensemble_predict_with_uncertainty(models, X_test, confidence_level=0.95):
    if isinstance(X_test, np.ndarray):
        X_test_tensor = torch.FloatTensor(X_test)
    else:
        X_test_tensor = X_test

    all_predictions = []

    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(X_test_tensor).numpy().flatten()
            all_predictions.append(pred)

    all_predictions = np.array(all_predictions)

    mean_log_pred = np.mean(all_predictions, axis=0)
    std_log_pred = np.std(all_predictions, axis=0)

    alpha = 1 - confidence_level
    z_score = 1.96  # For 95% confidence

    lower_log = mean_log_pred - z_score * std_log_pred
    upper_log = mean_log_pred + z_score * std_log_pred

    mean_pred = np.exp(mean_log_pred)
    lower_bound = np.exp(lower_log)
    upper_bound = np.exp(upper_log)

    return mean_pred, lower_bound, upper_bound


# ---- Run tests ----

# Test 1: average method
preds_avg = ensemble_predict(models, X_test_np, method='average')
print(f"[CLAIM 1] ensemble_predict 'average' output shape: {preds_avg.shape} (expected ({NUM_TEST},))")
assert preds_avg.shape == (NUM_TEST,), f"Shape mismatch: {preds_avg.shape}"
print(f"[CLAIM 2] All 'average' predictions > 0: {np.all(preds_avg > 0)} (expected True)")
assert np.all(preds_avg > 0), "Predictions should be positive (exp of log scale)"

# Test 2: median method
preds_med = ensemble_predict(models, X_test_np, method='median')
print(f"[CLAIM 3] ensemble_predict 'median' output shape: {preds_med.shape} (expected ({NUM_TEST},))")
assert preds_med.shape == (NUM_TEST,)
print(f"[CLAIM 4] All 'median' predictions > 0: {np.all(preds_med > 0)} (expected True)")
assert np.all(preds_med > 0)

# Test 3: weighted method (equal weights = same as average)
preds_weighted = ensemble_predict(models, X_test_np, method='weighted')
print(f"[CLAIM 5] ensemble_predict 'weighted' (equal weights) close to 'average': {np.allclose(preds_avg, preds_weighted)} (expected True)")
assert np.allclose(preds_avg, preds_weighted), "Equal weights should match average"

# Test 4: unknown method raises ValueError
try:
    ensemble_predict(models, X_test_np, method='unknown')
    print("[CLAIM 6] ValueError raised for unknown method: False (FAIL)")
    assert False, "Should have raised ValueError"
except ValueError as e:
    print(f"[CLAIM 6] ValueError raised for unknown method: True (expected True), msg='{e}'")

# Test 5: weighted_ensemble_predict with unequal weights
model_weights = [0.3, 0.25, 0.2, 0.15, 0.1]
preds_wt = weighted_ensemble_predict(models, model_weights, X_test_np)
print(f"[CLAIM 7] weighted_ensemble_predict output shape: {preds_wt.shape} (expected ({NUM_TEST},))")
assert preds_wt.shape == (NUM_TEST,)
print(f"[CLAIM 8] All weighted predictions > 0: {np.all(preds_wt > 0)} (expected True)")
assert np.all(preds_wt > 0)
# Unequal weights should produce different result from simple average
print(f"[CLAIM 9] Weighted (unequal) != simple average: {not np.allclose(preds_avg, preds_wt)} (expected True)")
assert not np.allclose(preds_avg, preds_wt), "Unequal weights should differ from simple average"

# Test 6: assertion error when model/weight mismatch
try:
    weighted_ensemble_predict(models, [0.5, 0.5], X_test_np)
    print("[CLAIM 10] AssertionError raised for weight mismatch: False (FAIL)")
    assert False, "Should have raised AssertionError"
except AssertionError as e:
    print(f"[CLAIM 10] AssertionError raised for weight mismatch: True (expected True)")

# Test 7: ensemble_predict_with_uncertainty
mean_pred, lower_bound, upper_bound = ensemble_predict_with_uncertainty(models, X_test_np)
print(f"[CLAIM 11] uncertainty mean_pred shape: {mean_pred.shape} (expected ({NUM_TEST},))")
assert mean_pred.shape == (NUM_TEST,)
print(f"[CLAIM 12] uncertainty lower_bound shape: {lower_bound.shape} (expected ({NUM_TEST},))")
assert lower_bound.shape == (NUM_TEST,)
print(f"[CLAIM 13] uncertainty upper_bound shape: {upper_bound.shape} (expected ({NUM_TEST},))")
assert upper_bound.shape == (NUM_TEST,)
print(f"[CLAIM 14] lower_bound < mean_pred < upper_bound (all): {np.all(lower_bound < mean_pred) and np.all(mean_pred < upper_bound)} (expected True)")
assert np.all(lower_bound < mean_pred) and np.all(mean_pred < upper_bound), "Bounds should bracket mean"
print(f"[CLAIM 15] All uncertainty predictions > 0: {np.all(mean_pred > 0)} (expected True)")
assert np.all(mean_pred > 0)

# Test 8: tensor input works as well as numpy
X_test_tensor = torch.FloatTensor(X_test_np)
preds_tensor = ensemble_predict(models, X_test_tensor, method='average')
print(f"[CLAIM 16] Tensor input gives same result as numpy input: {np.allclose(preds_avg, preds_tensor)} (expected True)")
assert np.allclose(preds_avg, preds_tensor), "Tensor and numpy input should produce identical results"

# Test 9: weight normalization check - verify normalized weights in weighted_ensemble_predict
# If weights [2, 2, 2, 2, 2] -> equivalent to equal weights -> should match average
preds_unnorm = weighted_ensemble_predict(models, [2, 2, 2, 2, 2], X_test_np)
print(f"[CLAIM 17] Unnormalized equal weights = average: {np.allclose(preds_avg, preds_unnorm)} (expected True)")
assert np.allclose(preds_avg, preds_unnorm), "After normalization, equal weights should match average"

print("\n=== All claims verified successfully ===")
print(f"Sample average predictions (first 5): {preds_avg[:5]}")
print(f"Sample weighted predictions (first 5): {preds_wt[:5]}")
print(f"Sample mean_pred (first 5): {mean_pred[:5]}")
print(f"Sample lower_bound (first 5): {lower_bound[:5]}")
print(f"Sample upper_bound (first 5): {upper_bound[:5]}")
