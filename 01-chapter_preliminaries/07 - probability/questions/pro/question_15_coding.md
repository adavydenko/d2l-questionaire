# Question 15: Probability Simulation Implementation

## Question Details
- **Question Number**: 15
- **Question Type**: Coding Exercise
- **Difficulty Level**: Medium (Coding - Basic to Hard range)
- **Learning Objective**: Implement probability simulations and verify theoretical results
- **Estimated Time**: 12 minutes
- **Bloom's Taxonomy Level**: Apply/Create

## Question Text

Implement a comprehensive probability simulation system that demonstrates key concepts from the D2L.ai probability chapter. Your implementation should use PyTorch for tensor operations and include proper visualization.

**Part A (4 points):** Complete the following PyTorch implementation for simulating the Law of Large Numbers:

```python
import torch
import matplotlib.pyplot as plt
import numpy as np

def simulate_coin_tosses(n_experiments, max_tosses=1000):
    """
    Simulate coin tosses to demonstrate Law of Large Numbers
    
    Args:
        n_experiments: Number of independent experiments to run
        max_tosses: Maximum number of tosses per experiment
    
    Returns:
        tuple: (toss_counts, head_proportions, theoretical_line)
    """
    # TODO: Implement the simulation
    # Hint: Use torch.rand() and boolean indexing
    # Return arrays showing convergence to 0.5
    
    pass  # Replace with your implementation

def plot_convergence(toss_counts, head_proportions, theoretical=0.5):
    """
    Plot the convergence of empirical probabilities to theoretical probability
    """
    # TODO: Create a plot showing multiple experiment lines and theoretical line
    pass  # Replace with your implementation
```

**Part B (3 points):** Implement a function to simulate the HIV testing scenario from the chapter:

```python
def simulate_hiv_testing(n_patients=100000, 
                        disease_prob=0.0015,
                        sensitivity=0.9985, 
                        specificity=0.9995):
    """
    Simulate HIV testing scenario to verify Bayes' theorem calculations
    
    Returns:
        dict: Contains simulation results and theoretical calculations
    """
    # TODO: 
    # 1. Generate random patients (disease status)
    # 2. Simulate single test results
    # 3. Calculate empirical positive predictive value
    # 4. Compare with theoretical Bayes' theorem result
    # 5. Simulate two independent tests and calculate joint PPV
    
    pass  # Replace with your implementation
```

**Part C (3 points):** Debug and fix the following code that attempts to simulate expectation and variance calculations:

```python
def simulate_expectation_variance(distribution_probs, values, n_samples=50000):
    """
    Simulate random sampling from a discrete distribution
    
    Args:
        distribution_probs: Tensor of probabilities for each value
        values: Tensor of possible values
        n_samples: Number of samples to draw
    
    Returns:
        dict: Theoretical vs empirical expectation and variance
    """
    # BUG: This code has several issues - find and fix them
    
    # Sample from distribution
    samples = torch.multinomial(distribution_probs, n_samples)  # BUG 1
    sampled_values = values[samples]
    
    # Calculate empirical statistics
    empirical_mean = torch.mean(sampled_values)
    empirical_var = torch.var(sampled_values)  # BUG 2
    
    # Calculate theoretical statistics
    theoretical_mean = torch.sum(values + distribution_probs)  # BUG 3
    theoretical_var = torch.sum(values**2 * distribution_probs) - theoretical_mean**2
    
    return {
        'empirical_mean': empirical_mean,
        'empirical_var': empirical_var,
        'theoretical_mean': theoretical_mean,
        'theoretical_var': theoretical_var,
        'mean_error': abs(empirical_mean - theoretical_mean),
        'var_error': abs(empirical_var - theoretical_var)
    }

# Test the function
probs = torch.tensor([0.2, 0.3, 0.4, 0.1])
vals = torch.tensor([1.0, 2.0, 3.0, 4.0])
result = simulate_expectation_variance(probs, vals)
print(result)
```

## Correct Answer

### Part A: Law of Large Numbers Implementation

```python
import torch
import matplotlib.pyplot as plt
import numpy as np

def simulate_coin_tosses(n_experiments, max_tosses=1000):
    """
    Simulate coin tosses to demonstrate Law of Large Numbers
    
    Args:
        n_experiments: Number of independent experiments to run
        max_tosses: Maximum number of tosses per experiment
    
    Returns:
        tuple: (toss_counts, head_proportions, theoretical_line)
    """
    # Generate random tosses for all experiments
    # Shape: (n_experiments, max_tosses)
    tosses = torch.rand(n_experiments, max_tosses) > 0.5
    
    # Calculate cumulative head counts
    cumulative_heads = torch.cumsum(tosses.float(), dim=1)
    
    # Calculate proportion of heads for each toss count
    toss_counts = torch.arange(1, max_tosses + 1).float()
    head_proportions = cumulative_heads / toss_counts.unsqueeze(0)
    
    # Theoretical line (always 0.5)
    theoretical_line = torch.full((max_tosses,), 0.5)
    
    return toss_counts, head_proportions, theoretical_line

def plot_convergence(toss_counts, head_proportions, theoretical=0.5):
    """
    Plot the convergence of empirical probabilities to theoretical probability
    """
    plt.figure(figsize=(12, 8))
    
    # Plot individual experiment lines (first 10 for clarity)
    n_to_plot = min(10, head_proportions.shape[0])
    for i in range(n_to_plot):
        plt.plot(toss_counts.numpy(), head_proportions[i].numpy(), 
                 alpha=0.3, linewidth=1, color='blue')
    
    # Plot mean of all experiments
    mean_proportions = torch.mean(head_proportions, dim=0)
    plt.plot(toss_counts.numpy(), mean_proportions.numpy(), 
             'r-', linewidth=3, label=f'Mean of {head_proportions.shape[0]} experiments')
    
    # Plot theoretical line
    plt.axhline(y=theoretical, color='black', linestyle='--', 
                linewidth=2, label='Theoretical probability (0.5)')
    
    plt.xlabel('Number of Tosses')
    plt.ylabel('Proportion of Heads')
    plt.title('Law of Large Numbers: Coin Toss Simulation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0.3, 0.7)
    
    # Add convergence bands
    plt.fill_between(toss_counts.numpy(), 
                     theoretical - 0.05, theoretical + 0.05, 
                     alpha=0.2, color='gray', label='±5% band')
    plt.legend()
    plt.show()

# Example usage
toss_counts, head_proportions, theoretical = simulate_coin_tosses(50, 1000)
plot_convergence(toss_counts, head_proportions)
```

### Part B: HIV Testing Simulation

```python
def simulate_hiv_testing(n_patients=100000, 
                        disease_prob=0.0015,
                        sensitivity=0.9985, 
                        specificity=0.9995):
    """
    Simulate HIV testing scenario to verify Bayes' theorem calculations
    
    Returns:
        dict: Contains simulation results and theoretical calculations
    """
    # Generate patient population
    has_disease = torch.rand(n_patients) < disease_prob
    n_diseased = torch.sum(has_disease).item()
    n_healthy = n_patients - n_diseased
    
    # Simulate single test results
    test1_results = torch.zeros(n_patients, dtype=torch.bool)
    
    # Positive results for diseased patients (sensitivity)
    diseased_indices = torch.where(has_disease)[0]
    diseased_positive = torch.rand(n_diseased) < sensitivity
    test1_results[diseased_indices] = diseased_positive
    
    # Positive results for healthy patients (1 - specificity)
    healthy_indices = torch.where(~has_disease)[0]
    healthy_positive = torch.rand(n_healthy) < (1 - specificity)
    test1_results[healthy_indices] = healthy_positive
    
    # Calculate single test metrics
    total_positive = torch.sum(test1_results).item()
    true_positive = torch.sum(has_disease & test1_results).item()
    
    empirical_ppv_single = true_positive / total_positive if total_positive > 0 else 0
    
    # Theoretical single test PPV (Bayes' theorem)
    theoretical_ppv_single = (
        sensitivity * disease_prob
    ) / (
        sensitivity * disease_prob + (1 - specificity) * (1 - disease_prob)
    )
    
    # Simulate second independent test for positive cases
    test2_results = torch.zeros(n_patients, dtype=torch.bool)
    positive_indices = torch.where(test1_results)[0]
    
    for idx in positive_indices:
        if has_disease[idx]:
            # Diseased patient: use sensitivity
            test2_results[idx] = torch.rand(1) < sensitivity
        else:
            # Healthy patient: use (1 - specificity)
            test2_results[idx] = torch.rand(1) < (1 - specificity)
    
    # Both tests positive metrics
    both_positive = test1_results & test2_results
    both_positive_count = torch.sum(both_positive).item()
    true_positive_both = torch.sum(has_disease & both_positive).item()
    
    empirical_ppv_both = true_positive_both / both_positive_count if both_positive_count > 0 else 0
    
    # Theoretical both tests PPV
    p_both_pos_given_disease = sensitivity ** 2
    p_both_pos_given_healthy = (1 - specificity) ** 2
    p_both_positive = (
        p_both_pos_given_disease * disease_prob + 
        p_both_pos_given_healthy * (1 - disease_prob)
    )
    theoretical_ppv_both = (
        p_both_pos_given_disease * disease_prob
    ) / p_both_positive
    
    return {
        'simulation_params': {
            'n_patients': n_patients,
            'disease_prevalence': disease_prob,
            'sensitivity': sensitivity,
            'specificity': specificity
        },
        'population_stats': {
            'n_diseased': n_diseased,
            'n_healthy': n_healthy,
            'actual_prevalence': n_diseased / n_patients
        },
        'single_test': {
            'empirical_ppv': empirical_ppv_single,
            'theoretical_ppv': theoretical_ppv_single,
            'ppv_error': abs(empirical_ppv_single - theoretical_ppv_single),
            'total_positive': total_positive,
            'true_positive': true_positive
        },
        'both_tests': {
            'empirical_ppv': empirical_ppv_both,
            'theoretical_ppv': theoretical_ppv_both,
            'ppv_error': abs(empirical_ppv_both - theoretical_ppv_both),
            'total_positive': both_positive_count,
            'true_positive': true_positive_both
        }
    }

# Example usage and verification
results = simulate_hiv_testing()
print(f"Single test - Empirical PPV: {results['single_test']['empirical_ppv']:.4f}")
print(f"Single test - Theoretical PPV: {results['single_test']['theoretical_ppv']:.4f}")
print(f"Both tests - Empirical PPV: {results['both_tests']['empirical_ppv']:.4f}")
print(f"Both tests - Theoretical PPV: {results['both_tests']['theoretical_ppv']:.4f}")
```

### Part C: Debugged Expectation and Variance Code

```python
def simulate_expectation_variance(distribution_probs, values, n_samples=50000):
    """
    Simulate random sampling from a discrete distribution
    
    Args:
        distribution_probs: Tensor of probabilities for each value
        values: Tensor of possible values
        n_samples: Number of samples to draw
    
    Returns:
        dict: Theoretical vs empirical expectation and variance
    """
    # FIXED: Sample indices, then map to values
    # BUG 1 FIX: multinomial with replacement=True for proper sampling
    sample_indices = torch.multinomial(distribution_probs, n_samples, replacement=True)
    sampled_values = values[sample_indices]
    
    # Calculate empirical statistics  
    empirical_mean = torch.mean(sampled_values)
    # BUG 2 FIX: Use unbiased=False to match theoretical calculation (population variance)
    empirical_var = torch.var(sampled_values, unbiased=False)
    
    # FIXED: Calculate theoretical statistics correctly
    # BUG 3 FIX: Use multiplication (*) instead of addition (+)
    theoretical_mean = torch.sum(values * distribution_probs)
    theoretical_var = torch.sum(values**2 * distribution_probs) - theoretical_mean**2
    
    return {
        'empirical_mean': empirical_mean.item(),
        'empirical_var': empirical_var.item(),
        'theoretical_mean': theoretical_mean.item(),
        'theoretical_var': theoretical_var.item(),
        'mean_error': abs(empirical_mean - theoretical_mean).item(),
        'var_error': abs(empirical_var - theoretical_var).item(),
        'n_samples': n_samples
    }

# Test the corrected function
probs = torch.tensor([0.2, 0.3, 0.4, 0.1])
vals = torch.tensor([1.0, 2.0, 3.0, 4.0])
result = simulate_expectation_variance(probs, vals)

print("Corrected Results:")
print(f"Theoretical Mean: {result['theoretical_mean']:.4f}")
print(f"Empirical Mean: {result['empirical_mean']:.4f}")
print(f"Mean Error: {result['mean_error']:.4f}")
print(f"Theoretical Variance: {result['theoretical_var']:.4f}")
print(f"Empirical Variance: {result['empirical_var']:.4f}")
print(f"Variance Error: {result['var_error']:.4f}")

# Verification: Manual calculation
manual_mean = 1.0*0.2 + 2.0*0.3 + 3.0*0.4 + 4.0*0.1  # Should be 2.4
manual_var = (1**2*0.2 + 2**2*0.3 + 3**2*0.4 + 4**2*0.1) - manual_mean**2
print(f"\nManual verification:")
print(f"Manual Mean: {manual_mean}")
print(f"Manual Variance: {manual_var}")
```

**Bug Explanations:**

**BUG 1**: `torch.multinomial()` was used incorrectly. It samples indices, not values directly. Need to map sampled indices back to actual values.

**BUG 2**: `torch.var()` uses unbiased estimation (Bessel's correction) by default, but theoretical calculation uses population variance. Set `unbiased=False` for consistency.

**BUG 3**: Used addition (`+`) instead of multiplication (`*`) for expectation calculation. Expectation is E[X] = Σ x_i * p_i, not Σ x_i + p_i.

## Detailed Explanation

**Learning Objectives Tested:**
1. **Law of Large Numbers**: Implementation demonstrates convergence of empirical frequencies to theoretical probabilities
2. **Bayes' Theorem**: HIV simulation verifies theoretical calculations with empirical results
3. **Expectation and Variance**: Debug exercise tests understanding of fundamental statistical calculations
4. **PyTorch Proficiency**: Uses appropriate tensor operations and statistical functions

**Key Programming Concepts:**
- Random number generation and probability sampling
- Tensor operations and broadcasting
- Statistical calculation implementation
- Debugging probabilistic code
- Visualization of probabilistic phenomena

**Common Errors Addressed:**
- Incorrect sampling procedures
- Biased vs unbiased variance calculations
- Basic mathematical errors in expectation formulas
- Tensor indexing and shape manipulation issues

**Real-World Applications:**
- Medical test validation through simulation
- Monte Carlo methods for probability estimation
- Statistical model verification
- A/B testing simulation frameworks

## Related Concepts/Topics
- Monte Carlo simulation methods
- Statistical hypothesis testing
- Bootstrap sampling
- Cross-validation techniques
- Probability density estimation
- Random number generation

## Industry Relevance
These coding skills are essential for:
- Data science model validation
- Statistical analysis and research
- Machine learning experimentation
- Financial modeling and risk assessment
- Clinical trial simulation
- Quality assurance in ML pipelines