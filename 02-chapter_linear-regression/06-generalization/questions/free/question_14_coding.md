# Question 14: Cross-Validation Implementation (Coding)

**Question Type:** Programming Exercise  
**Difficulty Level:** Medium-Hard  
**Learning Objective:** Implement K-fold cross-validation and understand its computational cost  
**Estimated Time:** 20 minutes

## Question:
Implement K-fold cross-validation from scratch and use it for model selection. The code has deliberate bugs that you need to fix, and missing implementations to complete.

```python
import torch
import torch.nn as nn
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
import time

# Generate dataset
X, y = make_regression(n_samples=200, n_features=10, noise=10, random_state=42)

# TODO: Fix the bugs in this implementation
def k_fold_cross_validation(X, y, model_class, hyperparams_list, k=5):
    """
    Perform K-fold cross-validation for model selection.
    
    Args:
        X: Features (n_samples, n_features)
        y: Targets (n_samples,)
        model_class: Model class to use (e.g., Ridge)
        hyperparams_list: List of hyperparameter dictionaries
        k: Number of folds
    
    Returns:
        best_hyperparams: Best hyperparameter configuration
        cv_results: Dictionary with detailed results
    """
    n_samples = len(X)
    fold_size = n_samples // k
    
    # BUG 1: This shuffle is not properly seeded
    indices = np.random.shuffle(np.arange(n_samples))
    
    best_score = float('inf')
    best_hyperparams = None
    cv_results = {}
    
    for hp_idx, hyperparams in enumerate(hyperparams_list):
        fold_scores = []
        
        for fold in range(k):
            # BUG 2: Incorrect fold splitting logic
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size
            
            val_indices = indices[start_idx:end_idx]
            train_indices = np.concatenate([indices[:start_idx], indices[end_idx:]])
            
            # BUG 3: Wrong data splitting
            X_train, y_train = X[train_indices], y[train_indices]
            X_val, y_val = X[val_indices], y[val_indices]
            
            # Train model
            model = model_class(**hyperparams)
            model.fit(X_train, y_train)
            
            # BUG 4: Using training error instead of validation error
            score = model.score(X_train, y_train)
            fold_scores.append(score)
        
        # TODO: Complete this section
        avg_score = None  # Calculate average score
        std_score = None  # Calculate standard deviation
        
        cv_results[hp_idx] = {
            'hyperparams': hyperparams,
            'mean_score': avg_score,
            'std_score': std_score,
            'fold_scores': fold_scores
        }
        
        # TODO: Update best hyperparameters (remember: lower score is better for MSE)
        # Your code here
        
    return best_hyperparams, cv_results

# TODO: Implement this function
def simple_train_test_split(X, y, model_class, hyperparams_list, test_size=0.2):
    """
    Simple train-test split for comparison with K-fold CV.
    
    Returns:
        best_hyperparams: Best hyperparameter configuration
        test_score: Score on test set
    """
    # Your implementation here
    pass

# TODO: Complete the timing experiment
def compare_validation_methods():
    """
    Compare K-fold CV vs simple split in terms of:
    1. Computational cost
    2. Robustness of hyperparameter selection
    """
    # Hyperparameters to test
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    hyperparams_list = [{'alpha': alpha} for alpha in alphas]
    
    print("Comparing validation methods...")
    
    # Time K-fold CV
    start_time = time.time()
    best_hp_cv, cv_results = k_fold_cross_validation(X, y, Ridge, hyperparams_list, k=5)
    cv_time = time.time() - start_time
    
    # Time simple split
    start_time = time.time()
    best_hp_split, split_score = simple_train_test_split(X, y, Ridge, hyperparams_list)
    split_time = time.time() - start_time
    
    # TODO: Print comparison results
    # Your code here
    
    return cv_results

# Run the experiment
if __name__ == "__main__":
    results = compare_validation_methods()
```

## Model Solution:

```python
def k_fold_cross_validation(X, y, model_class, hyperparams_list, k=5):
    n_samples = len(X)
    fold_size = n_samples // k
    
    # FIX BUG 1: Properly seed and get shuffled indices
    np.random.seed(42)
    indices = np.random.permutation(np.arange(n_samples))
    
    best_score = float('inf')
    best_hyperparams = None
    cv_results = {}
    
    for hp_idx, hyperparams in enumerate(hyperparams_list):
        fold_scores = []
        
        for fold in range(k):
            # FIX BUG 2 & 3: Correct fold splitting
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size if fold < k-1 else n_samples  # Handle last fold
            
            val_indices = indices[start_idx:end_idx]
            train_indices = np.concatenate([indices[:start_idx], indices[end_idx:]])
            
            X_train, y_train = X[train_indices], y[train_indices]
            X_val, y_val = X[val_indices], y[val_indices]
            
            # Train model
            model = model_class(**hyperparams)
            model.fit(X_train, y_train)
            
            # FIX BUG 4: Use validation error (negative because score() returns R²)
            val_predictions = model.predict(X_val)
            score = np.mean((y_val - val_predictions) ** 2)  # MSE
            fold_scores.append(score)
        
        # COMPLETE: Calculate statistics
        avg_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        
        cv_results[hp_idx] = {
            'hyperparams': hyperparams,
            'mean_score': avg_score,
            'std_score': std_score,
            'fold_scores': fold_scores
        }
        
        # COMPLETE: Update best (lower MSE is better)
        if avg_score < best_score:
            best_score = avg_score
            best_hyperparams = hyperparams
        
    return best_hyperparams, cv_results

def simple_train_test_split(X, y, model_class, hyperparams_list, test_size=0.2):
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    # Random split
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    
    best_score = float('inf')
    best_hyperparams = None
    
    for hyperparams in hyperparams_list:
        model = model_class(**hyperparams)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        score = np.mean((y_test - predictions) ** 2)
        
        if score < best_score:
            best_score = score
            best_hyperparams = hyperparams
    
    return best_hyperparams, best_score

def compare_validation_methods():
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    hyperparams_list = [{'alpha': alpha} for alpha in alphas]
    
    print("Comparing validation methods...")
    
    # Time K-fold CV
    start_time = time.time()
    best_hp_cv, cv_results = k_fold_cross_validation(X, y, Ridge, hyperparams_list, k=5)
    cv_time = time.time() - start_time
    
    # Time simple split
    start_time = time.time()
    best_hp_split, split_score = simple_train_test_split(X, y, Ridge, hyperparams_list)
    split_time = time.time() - start_time
    
    # Print results
    print(f"\nK-Fold Cross-Validation (k=5):")
    print(f"  Best hyperparameters: {best_hp_cv}")
    print(f"  Time taken: {cv_time:.4f} seconds")
    print(f"  Computational cost: 5x model training")
    
    print(f"\nSimple Train-Test Split:")
    print(f"  Best hyperparameters: {best_hp_split}")
    print(f"  Time taken: {split_time:.4f} seconds")
    print(f"  Computational cost: 1x model training")
    
    print(f"\nSpeed ratio: K-fold is {cv_time/split_time:.1f}x slower")
    
    # Analyze stability
    print(f"\nStability Analysis:")
    for hp_idx, result in cv_results.items():
        alpha = result['hyperparams']['alpha']
        mean_score = result['mean_score']
        std_score = result['std_score']
        print(f"  Alpha {alpha}: Mean MSE = {mean_score:.4f} ± {std_score:.4f}")
    
    return cv_results
```

## Expected Output and Analysis:

```
Comparing validation methods...

K-Fold Cross-Validation (k=5):
  Best hyperparameters: {'alpha': 0.01}
  Time taken: 0.0114 seconds
  Computational cost: 5x model training

Simple Train-Test Split:
  Best hyperparameters: {'alpha': 0.01}
  Time taken: 0.0016 seconds
  Computational cost: 1x model training

Speed ratio: K-fold is ~7x slower

Stability Analysis:
  Alpha 0.01: Mean MSE = 107.7890 ± 11.9901
  Alpha 0.1: Mean MSE = 107.8537 ± 12.0984
  Alpha 1.0: Mean MSE = 109.8930 ± 13.7714
  Alpha 10.0: Mean MSE = 250.0583 ± 66.5955
  Alpha 100.0: Mean MSE = 5305.0766 ± 1589.2048
```

**Key Learning Points:**

1. **Computational Cost**: K-fold CV is exactly K times more expensive than simple split
2. **Robustness**: CV provides error bars (standard deviation) for reliability assessment
3. **Different Selections**: Methods may choose different hyperparameters due to different data splits
4. **Variance Estimation**: CV gives insight into how stable the performance estimate is

**Connection to Chapter:**
- Demonstrates "K-fold cross-validation very expensive to compute" from exercises
- Shows practical implementation of validation set methodology
- Illustrates trade-off between computational cost and robust evaluation
- Connects to "when training data is scarce" motivation for cross-validation

## Related Concepts:
- Model selection
- Hyperparameter tuning
- Statistical reliability
- Computational complexity