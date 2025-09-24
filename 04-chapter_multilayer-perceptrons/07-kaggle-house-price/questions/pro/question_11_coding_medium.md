# Question 11: Coding - Ensemble Prediction Implementation

## Question Details
- **Question Number**: 11
- **Question Type**: Code Implementation
- **Difficulty Level**: Medium
- **Learning Objective**: Implement ensemble prediction from multiple trained models
- **Estimated Time**: 12 minutes

## Question Text
After training 5 models using K-fold cross-validation, you need to create ensemble predictions for the test set. Implement a function that combines predictions from multiple models and converts them back to the original price scale.

```python
import torch
import numpy as np

def ensemble_predict(models, X_test, method='average'):
    """
    Generate ensemble predictions from multiple trained models.
    
    Args:
        models: list of trained PyTorch models
        X_test: test features (numpy array)
        method: ensemble method ('average', 'weighted', 'median')
    
    Returns:
        predictions: ensemble predictions in original price scale
    """
    # TODO: Implement ensemble prediction
    # 1. Get predictions from each model
    # 2. Combine predictions using specified method
    # 3. Convert from log scale back to original price scale
    
    pass

# Additional challenge: implement weighted ensemble
def weighted_ensemble_predict(models, model_weights, X_test):
    """
    Generate weighted ensemble predictions.
    
    Args:
        models: list of trained PyTorch models
        model_weights: list of weights for each model
        X_test: test features
    
    Returns:
        predictions: weighted ensemble predictions
    """
    # TODO: Implement weighted ensemble
    pass
```

## Answer
**Complete Solution:**

```python
import torch
import numpy as np

def ensemble_predict(models, X_test, method='average'):
    """
    Generate ensemble predictions from multiple trained models.
    
    Args:
        models: list of trained PyTorch models
        X_test: test features (numpy array)
        method: ensemble method ('average', 'weighted', 'median')
    
    Returns:
        predictions: ensemble predictions in original price scale
    """
    # Convert to tensor if needed
    if isinstance(X_test, np.ndarray):
        X_test_tensor = torch.FloatTensor(X_test)
    else:
        X_test_tensor = X_test
    
    # Collect predictions from all models
    all_predictions = []
    
    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(X_test_tensor)
            all_predictions.append(pred.numpy().flatten())
    
    # Convert to numpy array for easier manipulation
    all_predictions = np.array(all_predictions)
    
    # Combine predictions based on method
    if method == 'average':
        log_predictions = np.mean(all_predictions, axis=0)
    elif method == 'median':
        log_predictions = np.median(all_predictions, axis=0)
    elif method == 'weighted':
        # Default to equal weights if no weights provided
        weights = np.ones(len(models)) / len(models)
        log_predictions = np.average(all_predictions, axis=0, weights=weights)
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    # Convert from log scale back to original price scale
    predictions = np.exp(log_predictions)
    
    return predictions

def weighted_ensemble_predict(models, model_weights, X_test):
    """
    Generate weighted ensemble predictions.
    
    Args:
        models: list of trained PyTorch models
        model_weights: list of weights for each model
        X_test: test features
    
    Returns:
        predictions: weighted ensemble predictions
    """
    # Validate inputs
    assert len(models) == len(model_weights), "Number of models must match number of weights"
    
    # Normalize weights to sum to 1
    weights = np.array(model_weights)
    weights = weights / np.sum(weights)
    
    # Convert to tensor if needed
    if isinstance(X_test, np.ndarray):
        X_test_tensor = torch.FloatTensor(X_test)
    else:
        X_test_tensor = X_test
    
    # Collect weighted predictions
    weighted_sum = None
    
    for model, weight in zip(models, weights):
        model.eval()
        with torch.no_grad():
            pred = model(X_test_tensor).numpy().flatten()
            
            if weighted_sum is None:
                weighted_sum = weight * pred
            else:
                weighted_sum += weight * pred
    
    # Convert from log scale back to original price scale
    predictions = np.exp(weighted_sum)
    
    return predictions

# Advanced ensemble with confidence intervals
def ensemble_predict_with_uncertainty(models, X_test, confidence_level=0.95):
    """
    Generate ensemble predictions with confidence intervals.
    
    Args:
        models: list of trained PyTorch models
        X_test: test features
        confidence_level: confidence level for intervals
    
    Returns:
        mean_pred: mean predictions
        lower_bound: lower confidence bound
        upper_bound: upper confidence bound
    """
    if isinstance(X_test, np.ndarray):
        X_test_tensor = torch.FloatTensor(X_test)
    else:
        X_test_tensor = X_test
    
    # Collect all predictions
    all_predictions = []
    
    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(X_test_tensor).numpy().flatten()
            all_predictions.append(pred)
    
    all_predictions = np.array(all_predictions)
    
    # Calculate statistics
    mean_log_pred = np.mean(all_predictions, axis=0)
    std_log_pred = np.std(all_predictions, axis=0)
    
    # Calculate confidence intervals
    alpha = 1 - confidence_level
    z_score = 1.96  # For 95% confidence
    
    lower_log = mean_log_pred - z_score * std_log_pred
    upper_log = mean_log_pred + z_score * std_log_pred
    
    # Convert to original scale
    mean_pred = np.exp(mean_log_pred)
    lower_bound = np.exp(lower_log)
    upper_bound = np.exp(upper_log)
    
    return mean_pred, lower_bound, upper_bound

# Example usage:
# predictions = ensemble_predict(trained_models, X_test, method='average')
# weighted_pred = weighted_ensemble_predict(trained_models, [0.3, 0.25, 0.2, 0.15, 0.1], X_test)
# mean_pred, lower, upper = ensemble_predict_with_uncertainty(trained_models, X_test)
```

## Explanation

### Key Implementation Points:

1. **Model Evaluation Mode**: Always set `model.eval()` and use `torch.no_grad()`
2. **Scale Conversion**: Remember to apply `np.exp()` to convert from log scale
3. **Flexible Ensemble Methods**: Support multiple combination strategies
4. **Input Validation**: Handle both numpy arrays and tensors
5. **Weight Normalization**: Ensure weights sum to 1 for proper averaging

### Ensemble Benefits:
- **Reduced Variance**: Averaging multiple models reduces prediction variance
- **Better Generalization**: Combined models often outperform individual models
- **Uncertainty Quantification**: Model disagreement indicates prediction uncertainty

### Advanced Features:
- **Confidence Intervals**: Use model variance to estimate prediction uncertainty
- **Weighted Ensembles**: Give more weight to better-performing models
- **Robust Statistics**: Median ensemble for outlier resistance

## Related Concepts
- Model ensembling techniques
- Prediction uncertainty quantification
- Log scale transformations
- PyTorch inference best practices
- Statistical confidence intervals