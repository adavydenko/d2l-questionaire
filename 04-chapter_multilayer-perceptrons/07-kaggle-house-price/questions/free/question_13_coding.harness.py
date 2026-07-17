# HARNESS for: question_13_coding.md (same folder)
# QUESTION-SHA256: 25563636a154e64aa9cbd94597451ef5234f322e5bcb93a83d3c868f94320d5b
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for Question 13: Advanced Cross-Validation Implementation
File: 04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/free/question_13_coding.md

Testable claims:
1. AdvancedKFold initializes correctly with given parameters
2. split() returns correct number of (train_idx, val_idx) tuples
3. cross_validate() runs without error and returns dict with expected keys
4. Summary statistics dict has 'mse', 'mae', 'r2' with 'mean','std','min','max'
5. ensemble_predict() with 'weighted' method returns tuple of 3 arrays with correct shape
6. 95% CI bounds satisfy lower_bound <= prediction <= upper_bound
7. plt.show() replaced by savefig to Agg backend (no display needed)

Epochs reduced from 50 to 10 to finish within 60 seconds.
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from scipy import stats

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


class AdvancedKFold:
    """
    Advanced K-Fold cross-validation for house price prediction.
    """

    def __init__(self,
                 n_splits: int = 5,
                 stratify_by_price: bool = True,
                 n_price_bins: int = 5,
                 temporal_column: Optional[str] = None,
                 random_state: int = 42):
        self.n_splits = n_splits
        self.stratify_by_price = stratify_by_price
        self.n_price_bins = n_price_bins
        self.temporal_column = temporal_column
        self.random_state = random_state
        np.random.seed(random_state)

    def _create_price_strata(self, y: pd.Series) -> np.ndarray:
        """
        Create price-based strata for stratified sampling.
        """
        bin_edges = np.quantile(y, np.linspace(0, 1, self.n_price_bins + 1))
        strata = np.digitize(y, bin_edges) - 1
        strata = np.clip(strata, 0, self.n_price_bins - 1)
        return strata

    def split(self, X: pd.DataFrame, y: pd.Series) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate stratified train/validation splits.
        """
        indices = np.arange(len(X))

        if self.temporal_column and self.temporal_column in X.columns:
            return self._temporal_split(X, y)
        elif self.stratify_by_price:
            return self._stratified_split(X, y)
        else:
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            return list(kf.split(X))

    def _temporal_split(self, X: pd.DataFrame, y: pd.Series) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create time-based splits for temporal validation.
        """
        temporal_order = X[self.temporal_column].argsort()
        n_samples = len(X)
        fold_size = n_samples // self.n_splits

        splits = []
        for i in range(self.n_splits):
            val_start = i * fold_size
            val_end = (i + 1) * fold_size if i < self.n_splits - 1 else n_samples

            val_indices = temporal_order[val_start:val_end]
            train_indices = np.concatenate([
                temporal_order[:val_start],
                temporal_order[val_end:]
            ])

            splits.append((train_indices, val_indices))

        return splits

    def _stratified_split(self, X: pd.DataFrame, y: pd.Series) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create stratified splits based on price ranges.
        """
        strata = self._create_price_strata(y)
        indices = np.arange(len(X))

        splits = []
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        fold_indices = [[] for _ in range(self.n_splits)]

        for stratum in range(self.n_price_bins):
            stratum_mask = strata == stratum
            stratum_indices = indices[stratum_mask]

            if len(stratum_indices) < self.n_splits:
                for i, idx in enumerate(stratum_indices):
                    fold_indices[i % self.n_splits].append(idx)
            else:
                stratum_splits = list(kf.split(stratum_indices))
                for fold, (_, val_idx) in enumerate(stratum_splits):
                    fold_indices[fold].extend(stratum_indices[val_idx])

        for fold in range(self.n_splits):
            val_indices = np.array(fold_indices[fold])
            train_indices = np.setdiff1d(indices, val_indices)
            splits.append((train_indices, val_indices))

        return splits

    def cross_validate(self,
                      model_class,
                      X: pd.DataFrame,
                      y: pd.Series,
                      model_params: Dict = None,
                      train_params: Dict = None) -> Dict:
        """
        Perform cross-validation with comprehensive evaluation.
        """
        if model_params is None:
            model_params = {}
        if train_params is None:
            train_params = {'epochs': 100, 'lr': 0.01, 'batch_size': 32}

        splits = self.split(X, y)
        results = {
            'fold_scores': [],
            'models': [],
            'predictions': [],
            'feature_importance': [],
            'training_history': []
        }

        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y.values, dtype=torch.float32).reshape(-1, 1)

        for fold, (train_idx, val_idx) in enumerate(splits):
            print(f"Training fold {fold + 1}/{self.n_splits}...")

            X_train, X_val = X_tensor[train_idx], X_tensor[val_idx]
            y_train, y_val = y_tensor[train_idx], y_tensor[val_idx]

            model = model_class(input_dim=X.shape[1], **model_params)
            optimizer = torch.optim.Adam(model.parameters(), lr=train_params['lr'])
            criterion = nn.MSELoss()

            history = {'train_loss': [], 'val_loss': []}

            for epoch in range(train_params['epochs']):
                model.train()
                optimizer.zero_grad()

                train_pred = model(X_train)
                train_loss = criterion(train_pred, y_train)

                train_loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_pred = model(X_val)
                    val_loss = criterion(val_pred, y_val)

                history['train_loss'].append(train_loss.item())
                history['val_loss'].append(val_loss.item())

            model.eval()
            with torch.no_grad():
                val_pred = model(X_val).numpy().flatten()
                val_true = y_val.numpy().flatten()

            fold_scores = {
                'mse': mean_squared_error(val_true, val_pred),
                'mae': mean_absolute_error(val_true, val_pred),
                'r2': 1 - np.var(val_true - val_pred) / np.var(val_true)
            }

            results['fold_scores'].append(fold_scores)
            results['models'].append(model)
            results['predictions'].append((val_idx, val_pred, val_true))
            results['training_history'].append(history)

            print(f"Fold {fold + 1} - MSE: {fold_scores['mse']:.4f}, "
                  f"MAE: {fold_scores['mae']:.4f}, R2: {fold_scores['r2']:.4f}")

        avg_scores = {}
        for metric in ['mse', 'mae', 'r2']:
            scores = [fold[metric] for fold in results['fold_scores']]
            avg_scores[metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores)
            }

        results['summary'] = avg_scores
        return results

    def ensemble_predict(self,
                        models: List,
                        X: pd.DataFrame,
                        method: str = 'weighted',
                        validation_scores: List[float] = None,
                        confidence_level: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate ensemble predictions with confidence intervals.
        """
        X_tensor = torch.tensor(X.values, dtype=torch.float32)

        predictions = []
        for model in models:
            model.eval()
            with torch.no_grad():
                pred = model(X_tensor).numpy().flatten()
                predictions.append(pred)

        predictions = np.array(predictions)

        if method == 'simple':
            ensemble_pred = np.mean(predictions, axis=0)

        elif method == 'weighted':
            if validation_scores is None:
                raise ValueError("Validation scores required for weighted averaging")

            weights = 1.0 / np.array(validation_scores)
            weights = weights / np.sum(weights)
            ensemble_pred = np.average(predictions, axis=0, weights=weights)

        else:
            raise ValueError(f"Unknown ensemble method: {method}")

        pred_std = np.std(predictions, axis=0)

        dof = len(models) - 1
        t_value = stats.t.ppf((1 + confidence_level) / 2, dof)

        margin_error = t_value * pred_std / np.sqrt(len(models))
        lower_bound = ensemble_pred - margin_error
        upper_bound = ensemble_pred + margin_error

        return ensemble_pred, lower_bound, upper_bound

    def plot_cv_results(self, results: Dict, save_path: Optional[str] = None):
        """
        Visualize cross-validation results.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        ax1 = axes[0, 0]
        for i, history in enumerate(results['training_history']):
            epochs = range(len(history['train_loss']))
            ax1.plot(epochs, history['train_loss'],
                    label=f'Fold {i+1} Train', alpha=0.7)
            ax1.plot(epochs, history['val_loss'],
                    label=f'Fold {i+1} Val', alpha=0.7, linestyle='--')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Curves Across Folds')
        ax1.legend()
        ax1.grid(True)

        ax2 = axes[0, 1]
        scores = [fold['mse'] for fold in results['fold_scores']]
        ax2.boxplot([scores])
        ax2.set_ylabel('MSE')
        ax2.set_title('Cross-Validation Score Distribution')
        ax2.grid(True)

        ax3 = axes[1, 0]
        all_pred, all_true = [], []
        for _, pred, true in results['predictions']:
            all_pred.extend(pred)
            all_true.extend(true)

        ax3.scatter(all_true, all_pred, alpha=0.6)
        min_val = min(min(all_true), min(all_pred))
        max_val = max(max(all_true), max(all_pred))
        ax3.plot([min_val, max_val], [min_val, max_val], 'r--')
        ax3.set_xlabel('Actual')
        ax3.set_ylabel('Predicted')
        ax3.set_title('Predictions vs Actual (All Folds)')
        ax3.grid(True)

        ax4 = axes[1, 1]
        residuals = np.array(all_pred) - np.array(all_true)
        ax4.scatter(all_true, residuals, alpha=0.6)
        ax4.axhline(y=0, color='r', linestyle='--')
        ax4.set_xlabel('Actual')
        ax4.set_ylabel('Residuals')
        ax4.set_title('Residual Plot')
        ax4.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # plt.show() replaced with savefig for non-interactive mode
        plt.savefig('/tmp/cv_results.png', dpi=100, bbox_inches='tight')
        plt.close()


class SimpleMLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64]):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def test_advanced_kfold():
    """
    Test the AdvancedKFold implementation.
    NOTE: epochs reduced from 50 to 10 to complete within 60 seconds.
    """
    np.random.seed(42)
    n_samples = 1000
    n_features = 10

    X = pd.DataFrame(np.random.randn(n_samples, n_features),
                     columns=[f'feature_{i}' for i in range(n_features)])

    y = (X.iloc[:, 0] * 2 + X.iloc[:, 1] * -1 +
         np.random.randn(n_samples) * 0.5 + 10)

    # --- CLAIM 1: AdvancedKFold initializes correctly ---
    cv = AdvancedKFold(
        n_splits=5,
        stratify_by_price=True,
        n_price_bins=5,
        random_state=42
    )
    assert cv.n_splits == 5
    assert cv.stratify_by_price is True
    assert cv.n_price_bins == 5
    assert cv.random_state == 42
    print("CLAIM 1 PASSED: AdvancedKFold initializes with correct parameters")

    # --- CLAIM 2: split() returns correct number of tuples ---
    splits = cv.split(X, y)
    assert len(splits) == 5, f"Expected 5 splits, got {len(splits)}"
    for i, (train_idx, val_idx) in enumerate(splits):
        assert len(train_idx) + len(val_idx) == n_samples, \
            f"Fold {i}: train+val != n_samples ({len(train_idx)}+{len(val_idx)} != {n_samples})"
    print(f"CLAIM 2 PASSED: split() returned {len(splits)} folds, all indices sum to {n_samples}")

    # --- CLAIM 3 & 4: cross_validate() runs and returns correct dict ---
    results = cv.cross_validate(
        model_class=SimpleMLPRegressor,
        X=X,
        y=y,
        model_params={'hidden_dims': [64, 32]},
        train_params={'epochs': 10, 'lr': 0.01}  # reduced from 50 for speed
    )

    assert 'fold_scores' in results
    assert 'models' in results
    assert 'predictions' in results
    assert 'summary' in results
    assert len(results['fold_scores']) == 5
    assert len(results['models']) == 5
    print("CLAIM 3 PASSED: cross_validate() returns dict with expected keys")

    # Check summary structure
    for metric in ['mse', 'mae', 'r2']:
        assert metric in results['summary'], f"Missing metric: {metric}"
        for stat in ['mean', 'std', 'min', 'max']:
            assert stat in results['summary'][metric], f"Missing stat {stat} for {metric}"
    print("CLAIM 4 PASSED: summary has mse/mae/r2 each with mean/std/min/max")

    # Print results
    print("\nCross-Validation Results:")
    for metric, stat_dict in results['summary'].items():
        print(f"{metric.upper()}: {stat_dict['mean']:.4f} +/- {stat_dict['std']:.4f}")

    # --- CLAIM 5: ensemble_predict() returns tuple of 3 arrays with correct shape ---
    validation_scores = [fold['mse'] for fold in results['fold_scores']]

    ensemble_pred, lower_bound, upper_bound = cv.ensemble_predict(
        models=results['models'],
        X=X.iloc[:100],
        method='weighted',
        validation_scores=validation_scores,
        confidence_level=0.95
    )

    assert ensemble_pred.shape == (100,), f"Expected shape (100,), got {ensemble_pred.shape}"
    assert lower_bound.shape == (100,), f"Expected shape (100,), got {lower_bound.shape}"
    assert upper_bound.shape == (100,), f"Expected shape (100,), got {upper_bound.shape}"
    print("CLAIM 5 PASSED: ensemble_predict() returns tuple of 3 arrays each with shape (100,)")

    # --- CLAIM 6: CI bounds satisfy lower <= pred <= upper ---
    assert np.all(lower_bound <= ensemble_pred + 1e-6), "Some lower bounds exceed predictions"
    assert np.all(upper_bound >= ensemble_pred - 1e-6), "Some upper bounds are below predictions"
    print("CLAIM 6 PASSED: 95% CI bounds are correctly ordered (lower <= pred <= upper)")

    print(f"\nEnsemble prediction sample:")
    print(f"Prediction: {ensemble_pred[0]:.4f}")
    print(f"95% CI: [{lower_bound[0]:.4f}, {upper_bound[0]:.4f}]")

    # --- CLAIM 7: Plot saves without error (plt.show replaced) ---
    cv.plot_cv_results(results, save_path='/tmp/cv_results_full.png')
    import os
    assert os.path.exists('/tmp/cv_results_full.png'), "Plot file was not created"
    print("CLAIM 7 PASSED: plot_cv_results() saves figure without error")

    return results


if __name__ == "__main__":
    test_results = test_advanced_kfold()
    print("\nAll claims verified successfully.")
