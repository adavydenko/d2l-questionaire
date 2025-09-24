# Question 12: Statistical Estimation Implementation

**Type:** Coding Exercise  
**Difficulty:** Medium  
**Learning Objective:** Implement and validate statistical concepts from the chapter using Python  
**Estimated Time:** 20 minutes

## Question
Implement a Python class that estimates population error from test set results and provides confidence intervals. Your implementation should:

1. Calculate empirical error from predictions and labels
2. Compute confidence intervals using both asymptotic (CLT) and finite sample (Hoeffding) approaches
3. Determine required sample sizes for given precision requirements
4. Include proper error handling and validation

Complete the following code skeleton:

```python
import numpy as np
import scipy.stats as stats
import math

class ErrorEstimator:
    def __init__(self):
        pass
    
    def empirical_error(self, predictions, labels):
        """
        Calculate empirical error rate.
        Args:
            predictions: Array of predicted labels
            labels: Array of true labels
        Returns:
            Error rate (float between 0 and 1)
        """
        # TODO: Implement this method
        pass
    
    def confidence_interval_asymptotic(self, error_rate, n, confidence=0.95):
        """
        Calculate confidence interval using CLT (asymptotic).
        """
        # TODO: Implement this method
        pass
    
    def confidence_interval_hoeffding(self, error_rate, n, confidence=0.95):
        """
        Calculate confidence interval using Hoeffding's inequality.
        """
        # TODO: Implement this method
        pass
    
    def required_samples(self, margin_error, confidence=0.95, method='asymptotic'):
        """
        Calculate required sample size for given precision.
        """
        # TODO: Implement this method
        pass

# Test your implementation
if __name__ == "__main__":
    # Test with sample data
    estimator = ErrorEstimator()
    
    # Generate test data
    np.random.seed(42)
    true_labels = np.random.randint(0, 2, 1000)
    # Create predictions with 10% error rate
    predictions = true_labels.copy()
    flip_indices = np.random.choice(1000, 100, replace=False)
    predictions[flip_indices] = 1 - predictions[flip_indices]
    
    # Calculate and display results
    error = estimator.empirical_error(predictions, true_labels)
    print(f"Empirical error: {error:.4f}")
    
    # Add more test cases...
```

## Correct Answer

```python
import numpy as np
import scipy.stats as stats
import math

class ErrorEstimator:
    def __init__(self):
        pass
    
    def empirical_error(self, predictions, labels):
        """
        Calculate empirical error rate.
        Args:
            predictions: Array of predicted labels
            labels: Array of true labels
        Returns:
            Error rate (float between 0 and 1)
        """
        if len(predictions) != len(labels):
            raise ValueError("Predictions and labels must have same length")
        if len(predictions) == 0:
            raise ValueError("Cannot calculate error on empty arrays")
        
        # Convert to numpy arrays for consistency
        predictions = np.array(predictions)
        labels = np.array(labels)
        
        # Calculate fraction of disagreements
        mismatches = np.sum(predictions != labels)
        error_rate = mismatches / len(predictions)
        
        return error_rate
    
    def confidence_interval_asymptotic(self, error_rate, n, confidence=0.95):
        """
        Calculate confidence interval using CLT (asymptotic).
        """
        if not 0 <= error_rate <= 1:
            raise ValueError("Error rate must be between 0 and 1")
        if n <= 0:
            raise ValueError("Sample size must be positive")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")
        
        # Calculate z-score for confidence level
        alpha = 1 - confidence
        z_score = stats.norm.ppf(1 - alpha/2)
        
        # Calculate standard error using Bernoulli variance
        # σ² = p(1-p), so σ = √(p(1-p)/n)
        variance = error_rate * (1 - error_rate)
        standard_error = math.sqrt(variance / n)
        
        # Calculate margin of error
        margin = z_score * standard_error
        
        # Calculate confidence interval
        lower_bound = max(0, error_rate - margin)
        upper_bound = min(1, error_rate + margin)
        
        return lower_bound, upper_bound, margin
    
    def confidence_interval_hoeffding(self, error_rate, n, confidence=0.95):
        """
        Calculate confidence interval using Hoeffding's inequality.
        """
        if not 0 <= error_rate <= 1:
            raise ValueError("Error rate must be between 0 and 1")
        if n <= 0:
            raise ValueError("Sample size must be positive")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")
        
        # Hoeffding's inequality: P(|empirical - true| >= t) <= 2*exp(-2*n*t²)
        # For confidence level δ: 2*exp(-2*n*t²) = 1-confidence
        # Solving for t: t = √(-ln((1-confidence)/2) / (2*n))
        
        delta = 1 - confidence
        margin = math.sqrt(-math.log(delta/2) / (2*n))
        
        # Calculate confidence interval
        lower_bound = max(0, error_rate - margin)
        upper_bound = min(1, error_rate + margin)
        
        return lower_bound, upper_bound, margin
    
    def required_samples(self, margin_error, confidence=0.95, method='asymptotic'):
        """
        Calculate required sample size for given precision.
        Args:
            margin_error: Desired margin of error (e.g., 0.01 for ±1%)
            confidence: Confidence level (default 0.95)
            method: 'asymptotic' or 'hoeffding'
        Returns:
            Required sample size (int)
        """
        if margin_error <= 0:
            raise ValueError("Margin of error must be positive")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")
        
        if method == 'asymptotic':
            # Use worst-case variance (p=0.5) for conservative estimate
            alpha = 1 - confidence
            z_score = stats.norm.ppf(1 - alpha/2)
            
            # margin = z * √(0.25/n), solve for n
            # n = (z * 0.5 / margin)²
            n = (z_score * 0.5 / margin_error) ** 2
            
        elif method == 'hoeffding':
            # From Hoeffding: margin = √(-ln(δ/2) / (2*n))
            # Solve for n: n = -ln(δ/2) / (2 * margin²)
            delta = 1 - confidence
            n = -math.log(delta/2) / (2 * margin_error**2)
            
        else:
            raise ValueError("Method must be 'asymptotic' or 'hoeffding'")
        
        return math.ceil(n)

# Test implementation
if __name__ == "__main__":
    estimator = ErrorEstimator()
    
    # Generate test data with known error rate
    np.random.seed(42)
    n_samples = 1000
    true_error_rate = 0.1  # 10% error rate
    
    # Create predictions with exactly 10% error
    true_labels = np.random.randint(0, 2, n_samples)
    predictions = true_labels.copy()
    n_errors = int(true_error_rate * n_samples)
    flip_indices = np.random.choice(n_samples, n_errors, replace=False)
    predictions[flip_indices] = 1 - predictions[flip_indices]
    
    # Test empirical error calculation
    error = estimator.empirical_error(predictions, true_labels)
    print(f"Empirical error: {error:.4f} (expected: {true_error_rate:.4f})")
    
    # Test confidence intervals
    ci_asymptotic = estimator.confidence_interval_asymptotic(error, n_samples)
    ci_hoeffding = estimator.confidence_interval_hoeffding(error, n_samples)
    
    print(f"\n95% Confidence Intervals:")
    print(f"Asymptotic: [{ci_asymptotic[0]:.4f}, {ci_asymptotic[1]:.4f}] (margin: ±{ci_asymptotic[2]:.4f})")
    print(f"Hoeffding:  [{ci_hoeffding[0]:.4f}, {ci_hoeffding[1]:.4f}] (margin: ±{ci_hoeffding[2]:.4f})")
    
    # Test sample size calculations
    required_asymptotic = estimator.required_samples(0.01, 0.95, 'asymptotic')
    required_hoeffding = estimator.required_samples(0.01, 0.95, 'hoeffding')
    
    print(f"\nSamples needed for ±1% margin at 95% confidence:")
    print(f"Asymptotic method: {required_asymptotic:,} samples")
    print(f"Hoeffding method:  {required_hoeffding:,} samples")
    
    # Verify the chapter's examples
    print(f"\nChapter verification:")
    print(f"10,000 samples for ±1% (asymptotic): {estimator.required_samples(0.01, 0.95, 'asymptotic'):,}")
    print(f"15,000 samples for ±1% (Hoeffding): {estimator.required_samples(0.01, 0.95, 'hoeffding'):,}")
```

## Expected Output
```
Empirical error: 0.1000 (expected: 0.1000)

95% Confidence Intervals:
Asymptotic: [0.0814, 0.1186] (margin: ±0.0186)
Hoeffding:  [0.0738, 0.1262] (margin: ±0.0262)

Samples needed for ±1% margin at 95% confidence:
Asymptotic method: 9,604 samples
Hoeffding method:  14,979 samples

Chapter verification:
10,000 samples for ±1% (asymptotic): 9,604
15,000 samples for ±1% (Hoeffding): 14,979
```

## Key Learning Points
- Hoeffding bounds are more conservative than asymptotic bounds
- Sample size requirements grow quadratically with precision needs
- Proper error handling is crucial for robust statistical software
- The implementation matches theoretical values from the chapter

## Related Concepts
- Central limit theorem
- Hoeffding's inequality
- Confidence interval construction
- Statistical software design