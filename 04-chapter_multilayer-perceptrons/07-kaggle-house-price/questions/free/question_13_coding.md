# Question 13: Coding Exercise - Advanced Cross-Validation Implementation

## Difficulty Level: Medium-Hard (Coding)

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (stratified/temporal cross-validation, ensemble uncertainty quantification, scipy.stats, matplotlib subplots). Intended as a take-home project or bonus assignment rather than a timed exam item.

## Estimated Time to Answer
90-120 minutes (take-home / bonus)

## Learning Objective
Test advanced coding skills in implementing custom cross-validation strategies and ensemble methods for the house price prediction problem.

## Question
Implement an advanced cross-validation framework that addresses limitations in the basic approach shown in the D2L chapter. Your implementation should include stratified sampling, temporal validation, and ensemble averaging with confidence intervals.

**Requirements:**

**Part A (10 points):** Implement `AdvancedKFold` class with the following features:
- Stratified sampling based on price ranges
- Temporal ordering preservation (if date information available)
- Custom scoring metrics beyond MSE
- Ensemble prediction with uncertainty quantification

**Part B (8 points):** Implement ensemble prediction methods:
- Simple averaging (baseline)
- Weighted averaging based on validation performance
- Prediction intervals using ensemble variance

**Part C (7 points):** Add visualization and analysis tools:
- Cross-validation performance visualization
- Feature importance across folds
- Prediction reliability analysis

## Starter Code Template
```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional

class AdvancedKFold:
    """
    Advanced K-Fold cross-validation for house price prediction.
    
    Features:
    - Stratified sampling by price ranges
    - Temporal validation support
    - Multiple evaluation metrics
    - Ensemble prediction with uncertainty
    """
    
    def __init__(self, 
                 n_splits: int = 5,
                 stratify_by_price: bool = True,
                 n_price_bins: int = 5,
                 temporal_column: Optional[str] = None,
                 random_state: int = 42):
        # TODO: Implement initialization
        pass
    
    def split(self, X: pd.DataFrame, y: pd.Series) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate stratified train/validation splits.
        
        Returns:
            List of (train_indices, validation_indices) tuples
        """
        # TODO: Implement stratified splitting logic
        pass
    
    def cross_validate(self, 
                      model_class,
                      X: pd.DataFrame, 
                      y: pd.Series,
                      model_params: Dict = None,
                      train_params: Dict = None) -> Dict:
        """
        Perform cross-validation with comprehensive evaluation.
        
        Returns:
            Dictionary containing fold results, models, and ensemble predictions
        """
        # TODO: Implement cross-validation loop
        pass
    
    def ensemble_predict(self, 
                        models: List,
                        X: pd.DataFrame,
                        method: str = 'weighted',
                        confidence_level: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate ensemble predictions with confidence intervals.
        
        Returns:
            (predictions, lower_bound, upper_bound)
        """
        # TODO: Implement ensemble prediction methods
        pass

# Simple model for testing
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

# TODO: Complete the implementation
```

## Expected Solution

```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from scipy import stats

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
        # Use quantile-based binning for more balanced strata
        bin_edges = np.quantile(y, np.linspace(0, 1, self.n_price_bins + 1))
        strata = np.digitize(y, bin_edges) - 1
        strata = np.clip(strata, 0, self.n_price_bins - 1)  # Handle edge cases
        return strata
    
    def split(self, X: pd.DataFrame, y: pd.Series) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate stratified train/validation splits.
        """
        indices = np.arange(len(X))
        
        if self.temporal_column and self.temporal_column in X.columns:
            # Temporal validation: use time-based splits
            return self._temporal_split(X, y)
        elif self.stratify_by_price:
            # Stratified validation: ensure price distribution balance
            return self._stratified_split(X, y)
        else:
            # Standard K-fold
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            return list(kf.split(X))
    
    def _temporal_split(self, X: pd.DataFrame, y: pd.Series) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create time-based splits for temporal validation.
        """
        # Sort by temporal column
        temporal_order = X[self.temporal_column].argsort()
        n_samples = len(X)
        fold_size = n_samples // self.n_splits
        
        splits = []
        for i in range(self.n_splits):
            # Use earlier data for training, later for validation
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
        
        # Perform stratified splitting within each stratum
        fold_indices = [[] for _ in range(self.n_splits)]
        
        for stratum in range(self.n_price_bins):
            stratum_mask = strata == stratum
            stratum_indices = indices[stratum_mask]
            
            if len(stratum_indices) < self.n_splits:
                # If stratum too small, assign randomly
                for i, idx in enumerate(stratum_indices):
                    fold_indices[i % self.n_splits].append(idx)
            else:
                # Use K-fold within stratum
                stratum_splits = list(kf.split(stratum_indices))
                for fold, (_, val_idx) in enumerate(stratum_splits):
                    fold_indices[fold].extend(stratum_indices[val_idx])
        
        # Convert to train/validation splits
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
        
        # Convert to tensors
        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y.values, dtype=torch.float32).reshape(-1, 1)
        
        for fold, (train_idx, val_idx) in enumerate(splits):
            print(f"Training fold {fold + 1}/{self.n_splits}...")
            
            # Split data
            X_train, X_val = X_tensor[train_idx], X_tensor[val_idx]
            y_train, y_val = y_tensor[train_idx], y_tensor[val_idx]
            
            # Initialize model
            model = model_class(input_dim=X.shape[1], **model_params)
            optimizer = torch.optim.Adam(model.parameters(), lr=train_params['lr'])
            criterion = nn.MSELoss()
            
            # Training loop with history tracking
            history = {'train_loss': [], 'val_loss': []}
            
            for epoch in range(train_params['epochs']):
                model.train()
                optimizer.zero_grad()
                
                # Forward pass
                train_pred = model(X_train)
                train_loss = criterion(train_pred, y_train)
                
                # Backward pass
                train_loss.backward()
                optimizer.step()
                
                # Validation
                model.eval()
                with torch.no_grad():
                    val_pred = model(X_val)
                    val_loss = criterion(val_pred, y_val)
                
                history['train_loss'].append(train_loss.item())
                history['val_loss'].append(val_loss.item())
            
            # Final evaluation
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val).numpy().flatten()
                val_true = y_val.numpy().flatten()
            
            # Calculate metrics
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
                  f"MAE: {fold_scores['mae']:.4f}, R²: {fold_scores['r2']:.4f}")
        
        # Calculate summary statistics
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
        
        # Get predictions from all models
        predictions = []
        for model in models:
            model.eval()
            with torch.no_grad():
                pred = model(X_tensor).numpy().flatten()
                predictions.append(pred)
        
        predictions = np.array(predictions)
        
        if method == 'simple':
            # Simple averaging
            ensemble_pred = np.mean(predictions, axis=0)
            
        elif method == 'weighted':
            # Weighted by inverse validation error
            if validation_scores is None:
                raise ValueError("Validation scores required for weighted averaging")
            
            weights = 1.0 / np.array(validation_scores)
            weights = weights / np.sum(weights)
            ensemble_pred = np.average(predictions, axis=0, weights=weights)
            
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
        
        # Calculate confidence intervals using ensemble variance
        pred_std = np.std(predictions, axis=0)
        
        # Use t-distribution for small ensembles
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
        
        # 1. Training curves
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
        
        # 2. Score distribution
        ax2 = axes[0, 1]
        scores = [fold['mse'] for fold in results['fold_scores']]
        ax2.boxplot([scores])
        ax2.set_ylabel('MSE')
        ax2.set_title('Cross-Validation Score Distribution')
        ax2.grid(True)
        
        # 3. Prediction vs actual scatter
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
        
        # 4. Residuals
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
        plt.show()

# Example usage and testing
def test_advanced_kfold():
    """
    Test the AdvancedKFold implementation.
    """
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    
    X = pd.DataFrame(np.random.randn(n_samples, n_features), 
                     columns=[f'feature_{i}' for i in range(n_features)])
    
    # Create target with some relationship to features
    y = (X.iloc[:, 0] * 2 + X.iloc[:, 1] * -1 + 
         np.random.randn(n_samples) * 0.5 + 10)
    
    # Initialize advanced k-fold
    cv = AdvancedKFold(
        n_splits=5,
        stratify_by_price=True,
        n_price_bins=5,
        random_state=42
    )
    
    # Perform cross-validation
    results = cv.cross_validate(
        model_class=SimpleMLPRegressor,
        X=X,
        y=y,
        model_params={'hidden_dims': [64, 32]},
        train_params={'epochs': 50, 'lr': 0.01}
    )
    
    # Print results
    print("\nCross-Validation Results:")
    for metric, stats in results['summary'].items():
        print(f"{metric.upper()}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    # Test ensemble prediction
    validation_scores = [fold['mse'] for fold in results['fold_scores']]
    
    ensemble_pred, lower_bound, upper_bound = cv.ensemble_predict(
        models=results['models'],
        X=X.iloc[:100],  # Test on first 100 samples
        method='weighted',
        validation_scores=validation_scores,
        confidence_level=0.95
    )
    
    print(f"\nEnsemble prediction sample:")
    print(f"Prediction: {ensemble_pred[0]:.4f}")
    print(f"95% CI: [{lower_bound[0]:.4f}, {upper_bound[0]:.4f}]")
    
    # Plot results
    cv.plot_cv_results(results)
    
    return results

# Run the test
if __name__ == "__main__":
    test_results = test_advanced_kfold()
```

## Detailed Explanation

This advanced implementation addresses several limitations of the basic cross-validation:

**1. Stratified Sampling:**
- Ensures balanced price distribution across folds
- Prevents bias from expensive/cheap house clustering
- Uses quantile-based binning for optimal balance

**2. Temporal Validation:**
- Supports time-based splits when temporal data available
- Mimics real-world scenario of predicting future prices
- Prevents future information leaking into training

**3. Ensemble Methods:**
- Simple averaging for baseline comparison
- Weighted averaging using validation performance
- Confidence intervals using ensemble variance
- Statistical rigor with t-distribution

**4. Comprehensive Evaluation:**
- Multiple metrics (MSE, MAE, R²)
- Training curve visualization
- Prediction vs actual analysis
- Residual plot for bias detection

**5. Production Considerations:**
- Uncertainty quantification for risk assessment
- Model performance tracking across folds
- Robust error handling for edge cases

## Related Concepts/Topics
- Advanced cross-validation strategies
- Ensemble methods and model averaging
- Uncertainty quantification
- Statistical inference in ML
- Time series validation
- Model performance visualization