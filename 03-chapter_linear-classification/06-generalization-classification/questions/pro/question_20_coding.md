# Question 20: Statistical Significance Testing with Multiple Comparisons

## Question Details
- **Question Number:** 20
- **Question Type:** Advanced Coding Exercise
- **Difficulty Level:** Medium to Hard
- **Category:** Coding Questions (10%)
- **Estimated Time:** 25 minutes

## Learning Objective
Test advanced understanding of false discovery problems and ability to implement proper statistical testing procedures for ML model comparison.

## Question Text
Implement a comprehensive system for comparing multiple ML models while controlling for false discovery. Your implementation should demonstrate understanding of the multiple testing problems discussed in the chapter.

### Part A: Hoeffding's Inequality Implementation (8 points)
```python
import numpy as np
from typing import List, Dict, Tuple
import scipy.stats as stats

def hoeffding_bound(empirical_error: float, n_samples: int, 
                   confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calculate confidence interval using Hoeffding's inequality.
    
    Args:
        empirical_error: Observed error rate
        n_samples: Number of test samples
        confidence: Desired confidence level (default 0.95)
    
    Returns:
        Tuple of (lower_bound, upper_bound) for the confidence interval
    
    Note: Implements the bound from chapter: P(|ε_D(f) - ε(f)| > δ) ≤ 2e^(-2nδ²)
    """
    # TODO: Implement Hoeffding's inequality bounds
    pass

def hoeffding_sample_size(desired_margin: float, 
                         confidence: float = 0.95) -> int:
    """
    Calculate required sample size for desired margin using Hoeffding's inequality.
    
    Args:
        desired_margin: Maximum acceptable error margin (δ)
        confidence: Desired confidence level
    
    Returns:
        Minimum required sample size
    """
    # TODO: Solve for n in Hoeffding's inequality
    pass
```

### Part B: Multiple Testing Correction (10 points)
```python
class ModelComparison:
    """
    Class for comparing multiple ML models with proper statistical controls.
    """
    
    def __init__(self, model_names: List[str], test_errors: List[float], 
                 n_samples: int):
        """
        Initialize model comparison.
        
        Args:
            model_names: Names of models being compared
            test_errors: Empirical error rates for each model
            n_samples: Size of test set used for all models
        """
        # TODO: Initialize and validate inputs
        pass
    
    def pairwise_significance_uncorrected(self, alpha: float = 0.05) -> Dict:
        """
        Perform pairwise significance tests WITHOUT multiple testing correction.
        WARNING: This demonstrates the false discovery problem!
        
        Args:
            alpha: Significance level
        
        Returns:
            Dictionary with test results
        """
        # TODO: Implement uncorrected pairwise tests
        pass
    
    def pairwise_significance_bonferroni(self, alpha: float = 0.05) -> Dict:
        """
        Perform pairwise significance tests WITH Bonferroni correction.
        
        Args:
            alpha: Family-wise error rate
        
        Returns:
            Dictionary with corrected test results
        """
        # TODO: Implement Bonferroni-corrected tests
        pass
    
    def best_model_with_confidence(self, confidence: float = 0.95) -> Dict:
        """
        Select best model with confidence intervals.
        
        Args:
            confidence: Confidence level for intervals
        
        Returns:
            Dictionary with best model and statistical evidence
        """
        # TODO: Implement best model selection with proper uncertainty
        pass
```

### Part C: Simulation of False Discovery (7 points)
```python
def simulate_false_discovery(n_models: int = 20, n_samples: int = 1000, 
                           true_error: float = 0.2, n_simulations: int = 1000) -> Dict:
    """
    Simulate the false discovery problem when comparing multiple models.
    
    Args:
        n_models: Number of models to compare
        n_samples: Test set size
        true_error: True population error for all models (they're all equal!)
        n_simulations: Number of simulation runs
    
    Returns:
        Dictionary with false discovery statistics
    """
    # TODO: Simulate multiple model comparison and measure false discovery rates
    pass
```

## Sample Solution

### Part A: Hoeffding's Inequality Implementation
```python
import numpy as np
from typing import List, Dict, Tuple
import scipy.stats as stats
import itertools

def hoeffding_bound(empirical_error: float, n_samples: int, 
                   confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calculate confidence interval using Hoeffding's inequality.
    """
    if not 0 <= empirical_error <= 1:
        raise ValueError("Empirical error must be between 0 and 1")
    
    if n_samples <= 0:
        raise ValueError("Sample size must be positive")
    
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1")
    
    # From Hoeffding's inequality: P(|ε_D(f) - ε(f)| > δ) ≤ 2e^(-2nδ²)
    # For confidence level, we want: 2e^(-2nδ²) = 1 - confidence
    alpha = 1 - confidence
    
    # Solve for δ: δ = √(-ln(α/2) / (2n))
    delta = np.sqrt(-np.log(alpha / 2) / (2 * n_samples))
    
    lower_bound = max(0.0, empirical_error - delta)
    upper_bound = min(1.0, empirical_error + delta)
    
    return (lower_bound, upper_bound)

def hoeffding_sample_size(desired_margin: float, 
                         confidence: float = 0.95) -> int:
    """
    Calculate required sample size for desired margin using Hoeffding's inequality.
    """
    alpha = 1 - confidence
    
    # From δ = √(-ln(α/2) / (2n)), solve for n:
    # n = -ln(α/2) / (2δ²)
    required_n = -np.log(alpha / 2) / (2 * desired_margin ** 2)
    
    return int(np.ceil(required_n))
```

### Part B: Multiple Testing Correction
```python
class ModelComparison:
    """
    Class for comparing multiple ML models with proper statistical controls.
    """
    
    def __init__(self, model_names: List[str], test_errors: List[float], 
                 n_samples: int):
        if len(model_names) != len(test_errors):
            raise ValueError("Model names and errors must have same length")
        
        if not all(0 <= err <= 1 for err in test_errors):
            raise ValueError("All test errors must be between 0 and 1")
        
        if n_samples <= 0:
            raise ValueError("Sample size must be positive")
        
        self.model_names = model_names
        self.test_errors = np.array(test_errors)
        self.n_samples = n_samples
        self.n_models = len(model_names)
    
    def _two_sample_test(self, error1: float, error2: float, alpha: float) -> Dict:
        """
        Perform two-sample test for difference in error rates.
        Using normal approximation for difference of proportions.
        """
        # Standard error for difference of proportions
        se1 = np.sqrt(error1 * (1 - error1) / self.n_samples)
        se2 = np.sqrt(error2 * (1 - error2) / self.n_samples)
        se_diff = np.sqrt(se1**2 + se2**2)
        
        # Test statistic
        diff = error1 - error2
        z_stat = diff / se_diff if se_diff > 0 else 0
        
        # Two-tailed p-value
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
        return {
            'difference': diff,
            'z_statistic': z_stat,
            'p_value': p_value,
            'significant': p_value < alpha
        }
    
    def pairwise_significance_uncorrected(self, alpha: float = 0.05) -> Dict:
        """Perform uncorrected pairwise tests - demonstrates false discovery!"""
        results = []
        
        for i, j in itertools.combinations(range(self.n_models), 2):
            name1, name2 = self.model_names[i], self.model_names[j]
            error1, error2 = self.test_errors[i], self.test_errors[j]
            
            test_result = self._two_sample_test(error1, error2, alpha)
            test_result.update({
                'model1': name1,
                'model2': name2,
                'error1': error1,
                'error2': error2
            })
            results.append(test_result)
        
        n_comparisons = len(results)
        n_significant = sum(1 for r in results if r['significant'])
        
        return {
            'tests': results,
            'n_comparisons': n_comparisons,
            'n_significant': n_significant,
            'alpha_used': alpha,
            'expected_false_positives': n_comparisons * alpha,
            'warning': 'NO MULTIPLE TESTING CORRECTION APPLIED!'
        }
    
    def pairwise_significance_bonferroni(self, alpha: float = 0.05) -> Dict:
        """Perform Bonferroni-corrected pairwise tests."""
        n_comparisons = self.n_models * (self.n_models - 1) // 2
        corrected_alpha = alpha / n_comparisons
        
        results = []
        for i, j in itertools.combinations(range(self.n_models), 2):
            name1, name2 = self.model_names[i], self.model_names[j]
            error1, error2 = self.test_errors[i], self.test_errors[j]
            
            test_result = self._two_sample_test(error1, error2, corrected_alpha)
            test_result.update({
                'model1': name1,
                'model2': name2,
                'error1': error1,
                'error2': error2,
                'corrected_alpha': corrected_alpha
            })
            results.append(test_result)
        
        n_significant = sum(1 for r in results if r['significant'])
        
        return {
            'tests': results,
            'n_comparisons': n_comparisons,
            'n_significant': n_significant,
            'family_wise_alpha': alpha,
            'corrected_alpha': corrected_alpha,
            'correction': 'Bonferroni'
        }
    
    def best_model_with_confidence(self, confidence: float = 0.95) -> Dict:
        """Select best model with proper uncertainty quantification."""
        best_idx = np.argmin(self.test_errors)
        best_error = self.test_errors[best_idx]
        best_name = self.model_names[best_idx]
        
        # Confidence interval for best model
        ci_lower, ci_upper = hoeffding_bound(best_error, self.n_samples, confidence)
        
        # Check if best model is significantly better than others
        significantly_better_than = []
        for i, (name, error) in enumerate(zip(self.model_names, self.test_errors)):
            if i != best_idx:
                # Conservative test: does best model's CI upper bound < other model's CI lower bound?
                other_ci_lower, other_ci_upper = hoeffding_bound(error, self.n_samples, confidence)
                if ci_upper < other_ci_lower:
                    significantly_better_than.append(name)
        
        return {
            'best_model': best_name,
            'best_error': best_error,
            'confidence_interval': (ci_lower, ci_upper),
            'significantly_better_than': significantly_better_than,
            'confidence_level': confidence,
            'method': 'Conservative comparison using non-overlapping confidence intervals'
        }
```

### Part C: False Discovery Simulation
```python
def simulate_false_discovery(n_models: int = 20, n_samples: int = 1000, 
                           true_error: float = 0.2, n_simulations: int = 1000) -> Dict:
    """
    Simulate the false discovery problem when comparing multiple models.
    """
    false_discoveries_uncorrected = 0
    false_discoveries_bonferroni = 0
    
    for sim in range(n_simulations):
        # Generate test results for n_models, all with same true error rate
        # Each model's observed error follows Binomial(n_samples, true_error) / n_samples
        observed_errors = np.random.binomial(n_samples, true_error, n_models) / n_samples
        model_names = [f"Model_{i}" for i in range(n_models)]
        
        # Create comparison object
        comparison = ModelComparison(model_names, observed_errors, n_samples)
        
        # Test uncorrected
        uncorrected_results = comparison.pairwise_significance_uncorrected(alpha=0.05)
        if uncorrected_results['n_significant'] > 0:
            false_discoveries_uncorrected += 1
        
        # Test with Bonferroni correction
        bonferroni_results = comparison.pairwise_significance_bonferroni(alpha=0.05)
        if bonferroni_results['n_significant'] > 0:
            false_discoveries_bonferroni += 1
    
    # Calculate theoretical expectation
    n_comparisons = n_models * (n_models - 1) // 2
    theoretical_false_discovery_rate = 1 - (0.95 ** n_comparisons)
    
    return {
        'simulation_parameters': {
            'n_models': n_models,
            'n_samples': n_samples,
            'true_error': true_error,
            'n_simulations': n_simulations,
            'n_comparisons_per_sim': n_comparisons
        },
        'uncorrected_results': {
            'false_discovery_rate': false_discoveries_uncorrected / n_simulations,
            'theoretical_rate': theoretical_false_discovery_rate
        },
        'bonferroni_results': {
            'false_discovery_rate': false_discoveries_bonferroni / n_simulations,
            'theoretical_rate': 0.05  # Family-wise error rate
        },
        'conclusion': {
            'uncorrected_problem': f"Uncorrected testing leads to ~{100*theoretical_false_discovery_rate:.1f}% false discovery rate!",
            'bonferroni_solution': "Bonferroni correction controls family-wise error rate at 5%"
        }
    }

# Example usage and testing
if __name__ == "__main__":
    # Test Hoeffding bounds vs CLT
    print("Comparing Hoeffding vs CLT bounds:")
    for n in [100, 1000, 10000]:
        emp_error = 0.2
        hoeff_bounds = hoeffding_bound(emp_error, n, 0.95)
        
        # CLT bounds for comparison
        std_dev = np.sqrt(emp_error * (1 - emp_error) / n)
        clt_bounds = (emp_error - 1.96*std_dev, emp_error + 1.96*std_dev)
        
        print(f"n={n:5d}: Hoeffding=[{hoeff_bounds[0]:.3f}, {hoeff_bounds[1]:.3f}], "
              f"CLT=[{clt_bounds[0]:.3f}, {clt_bounds[1]:.3f}]")
    
    # Test model comparison
    print("\nModel comparison example:")
    models = ["Model_A", "Model_B", "Model_C"]
    errors = [0.18, 0.22, 0.19]
    comparison = ModelComparison(models, errors, 5000)
    
    best_result = comparison.best_model_with_confidence()
    print(f"Best model: {best_result['best_model']} with {best_result['best_error']:.3f} error")
    print(f"95% CI: [{best_result['confidence_interval'][0]:.3f}, {best_result['confidence_interval'][1]:.3f}]")
    
    # Simulate false discovery
    print("\nSimulating false discovery problem...")
    sim_results = simulate_false_discovery(n_models=10, n_simulations=500)
    print(f"Uncorrected false discovery rate: {sim_results['uncorrected_results']['false_discovery_rate']:.3f}")
    print(f"Bonferroni false discovery rate: {sim_results['bonferroni_results']['false_discovery_rate']:.3f}")
```

## Grading Rubric (Total: 25 points)

### Implementation Correctness (15 points):
- **Hoeffding bounds (5 points)**: Correct mathematical implementation
- **Multiple testing (7 points)**: Proper Bonferroni correction and comparison logic
- **Simulation (3 points)**: Correct false discovery rate simulation

### Statistical Understanding (6 points):
- **Theoretical knowledge (3 points)**: Correct application of statistical concepts
- **Practical insight (3 points)**: Understanding of when to use different methods

### Code Quality (4 points):
- **Structure and documentation (2 points)**: Well-organized, documented code
- **Error handling (2 points)**: Proper input validation and edge cases

## Key Learning Points Demonstrated:
1. **Hoeffding vs CLT**: Different approaches to confidence intervals
2. **Multiple Testing Problem**: How repeated testing inflates false positive rates
3. **Bonferroni Correction**: Conservative but valid multiple testing control
4. **Practical Model Comparison**: How to properly compare ML models
5. **False Discovery**: Quantitative demonstration of the problem from the chapter

## Related Concepts
- Hoeffding's inequality
- Multiple hypothesis testing
- Bonferroni correction
- False discovery rate
- Statistical significance
- Confidence intervals

## Reference to Course Material
Directly implements and demonstrates the statistical concepts and problems discussed throughout the chapter, particularly the false discovery section and Hoeffding's inequality.
