# Question 19: Implement Empirical Error Calculation

## Question Details
- **Question Number:** 19
- **Question Type:** Coding Exercise (Basic)
- **Difficulty Level:** Basic to Medium
- **Category:** Coding Questions (10%)
- **Estimated Time:** 15 minutes

## Learning Objective
Test practical understanding of empirical error concepts through implementation and ability to connect theory to code.

## Question Text
Implement Python functions to calculate empirical error and analyze its properties. Your code should demonstrate understanding of the statistical concepts discussed in the chapter.

### Part A: Basic Implementation (6 points)
Complete the following function to calculate empirical error:

```python
import numpy as np
from typing import Tuple

def calculate_empirical_error(predictions: np.ndarray, 
                            true_labels: np.ndarray) -> float:
    """
    Calculate empirical error (fraction of misclassified examples).
    
    Args:
        predictions: 1D array of predicted binary labels (0 or 1)
        true_labels: 1D array of true binary labels (0 or 1)
    
    Returns:
        Empirical error as a float between 0 and 1
    
    Raises:
        ValueError: If inputs have different lengths or invalid values
    """
    # TODO: Implement this function
    pass
```

### Part B: Statistical Analysis (8 points)
Implement functions to analyze empirical error properties:

```python
def estimate_error_standard_deviation(empirical_error: float, 
                                     n_samples: int) -> float:
    """
    Estimate standard deviation of empirical error using Central Limit Theorem.
    
    Args:
        empirical_error: Observed empirical error rate
        n_samples: Number of test samples
    
    Returns:
        Estimated standard deviation of the error estimate
    """
    # TODO: Implement using formula from chapter
    pass

def confidence_interval_95(empirical_error: float, 
                          n_samples: int) -> Tuple[float, float]:
    """
    Calculate 95% confidence interval for population error.
    
    Args:
        empirical_error: Observed empirical error rate
        n_samples: Number of test samples
    
    Returns:
        Tuple of (lower_bound, upper_bound) for 95% confidence interval
    """
    # TODO: Implement using CLT approximation
    pass
```

### Part C: Application (6 points)
Write code to test your implementation and demonstrate the concepts:

```python
# TODO: Create test data and demonstrate your functions
# Show how confidence intervals change with sample size
# Include at least one example that matches the chapter's numerical examples
```

## Correct Solution

### Part A: Basic Implementation
```python
import numpy as np
from typing import Tuple

def calculate_empirical_error(predictions: np.ndarray, 
                            true_labels: np.ndarray) -> float:
    """
    Calculate empirical error (fraction of misclassified examples).
    
    Args:
        predictions: 1D array of predicted binary labels (0 or 1)
        true_labels: 1D array of true binary labels (0 or 1)
    
    Returns:
        Empirical error as a float between 0 and 1
    
    Raises:
        ValueError: If inputs have different lengths or invalid values
    """
    # Input validation
    if len(predictions) != len(true_labels):
        raise ValueError("Predictions and true labels must have same length")
    
    if len(predictions) == 0:
        raise ValueError("Cannot calculate error for empty arrays")
    
    # Check for valid binary labels
    if not np.all(np.isin(predictions, [0, 1])):
        raise ValueError("Predictions must be binary (0 or 1)")
    
    if not np.all(np.isin(true_labels, [0, 1])):
        raise ValueError("True labels must be binary (0 or 1)")
    
    # Calculate empirical error: ε_D(f) = (1/n) * Σ[i=1 to n] 1(f(x_i) ≠ y_i)
    misclassified = np.sum(predictions != true_labels)
    n_samples = len(predictions)
    
    return float(misclassified) / n_samples
```

### Part B: Statistical Analysis
```python
def estimate_error_standard_deviation(empirical_error: float, 
                                     n_samples: int) -> float:
    """
    Estimate standard deviation of empirical error using Central Limit Theorem.
    
    Args:
        empirical_error: Observed empirical error rate
        n_samples: Number of test samples
    
    Returns:
        Estimated standard deviation of the error estimate
    """
    if not 0 <= empirical_error <= 1:
        raise ValueError("Empirical error must be between 0 and 1")
    
    if n_samples <= 0:
        raise ValueError("Number of samples must be positive")
    
    # For Bernoulli random variable: σ = √[ε(f) * (1 - ε(f))]
    # Standard deviation of estimate: σ_estimate = σ / √n
    variance = empirical_error * (1 - empirical_error)
    std_dev = np.sqrt(variance / n_samples)
    
    return std_dev

def confidence_interval_95(empirical_error: float, 
                          n_samples: int) -> Tuple[float, float]:
    """
    Calculate 95% confidence interval for population error.
    
    Args:
        empirical_error: Observed empirical error rate
        n_samples: Number of test samples
    
    Returns:
        Tuple of (lower_bound, upper_bound) for 95% confidence interval
    """
    std_dev = estimate_error_standard_deviation(empirical_error, n_samples)
    
    # 95% confidence ≈ ±1.96 standard deviations
    margin_of_error = 1.96 * std_dev
    
    lower_bound = max(0.0, empirical_error - margin_of_error)
    upper_bound = min(1.0, empirical_error + margin_of_error)
    
    return (lower_bound, upper_bound)
```

### Part C: Application and Testing
```python
# Test the implementation with examples from the chapter
def test_implementation():
    # Example 1: Perfect classifier
    perfect_pred = np.array([1, 0, 1, 0, 1])
    perfect_true = np.array([1, 0, 1, 0, 1])
    error1 = calculate_empirical_error(perfect_pred, perfect_true)
    print(f"Perfect classifier error: {error1:.3f}")  # Should be 0.0
    
    # Example 2: Random classifier (50% error)
    random_pred = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    random_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    error2 = calculate_empirical_error(random_pred, random_true)
    print(f"Random classifier error: {error2:.3f}")  # Should be 0.5
    
    # Example 3: Confidence intervals with different sample sizes
    print("\nConfidence intervals for 20% error rate:")
    
    for n in [100, 1000, 10000]:
        std_dev = estimate_error_standard_deviation(0.20, n)
        ci_lower, ci_upper = confidence_interval_95(0.20, n)
        
        print(f"n={n:5d}: std_dev={std_dev:.4f}, "
              f"95% CI=[{ci_lower:.3f}, {ci_upper:.3f}]")
    
    # Example 4: Reproducing chapter's numerical example
    # "To achieve 95% confidence that ε_D(f) is within ±0.01 of true error"
    target_margin = 0.01
    confidence_level = 0.95
    
    # For worst case (σ = 0.5), find required sample size
    z_score = 1.96  # 95% confidence
    required_std = target_margin / z_score
    
    # σ/√n = required_std → n = (σ/required_std)²
    worst_case_sigma = 0.5
    required_n = (worst_case_sigma / required_std) ** 2
    
    print(f"\nTo achieve ±{target_margin} margin with 95% confidence:")
    print(f"Required sample size: {required_n:.0f} (chapter says ~10,000)")
    
    # Verify with actual calculation
    actual_std = worst_case_sigma / np.sqrt(10000)
    actual_margin = 1.96 * actual_std
    print(f"With 10,000 samples: margin = ±{actual_margin:.4f}")

# Run the tests
if __name__ == "__main__":
    test_implementation()
```

## Expected Output
```
Perfect classifier error: 0.000
Random classifier error: 0.500

Confidence intervals for 20% error rate:
n=  100: std_dev=0.0400, 95% CI=[0.122, 0.278]
n= 1000: std_dev=0.0126, 95% CI=[0.175, 0.225]
n=10000: std_dev=0.0040, 95% CI=[0.192, 0.208]

To achieve ±0.01 margin with 95% confidence:
Required sample size: 9604 (chapter says ~10,000)
With 10,000 samples: margin = ±0.0098
```

## Grading Rubric (Total: 20 points)

### Code Correctness (12 points):
- **Part A (4 points)**: Correct empirical error calculation with proper validation
- **Part B (6 points)**: Correct statistical functions using CLT formulas
- **Part C (2 points)**: Meaningful test cases and demonstrations

### Code Quality (4 points):
- **Clean Code (2 points)**: Readable, well-structured code
- **Documentation (2 points)**: Clear docstrings and comments

### Conceptual Understanding (4 points):
- **Theory Connection (2 points)**: Code correctly implements theoretical concepts
- **Practical Application (2 points)**: Demonstrates understanding through examples

### Common Mistakes to Avoid:
- Forgetting input validation
- Using incorrect CLT formula
- Not handling edge cases (empty arrays, error rates of 0 or 1)
- Missing connection to chapter's numerical examples

## Related Concepts
- Empirical error formula
- Central Limit Theorem
- Bernoulli random variables
- Confidence intervals
- Statistical estimation

## Reference to Course Material
Directly implements the mathematical formulations presented in the chapter, particularly the empirical error definition and CLT-based confidence intervals.
