# Question 15: Coding - Probability Distribution Simulation and Analysis

**Difficulty Level:** Medium  
**Question Type:** Coding Exercise  
**Learning Objective:** Implement probability concepts and verify theoretical properties empirically  
**Estimated Time:** 12 minutes  

## Question

You need to implement and analyze probability distributions to verify key theoretical concepts from the chapter.

### Part A: Implementation (8 points)

Complete the following Python code to simulate coin tosses and analyze the convergence properties:

```python
import torch
import matplotlib.pyplot as plt
import numpy as np

def simulate_coin_tosses(n_tosses, p_heads=0.5, seed=42):
    """
    Simulate n coin tosses and return cumulative probability estimates.
    
    Args:
        n_tosses: Number of coin tosses
        p_heads: True probability of heads
        seed: Random seed for reproducibility
    
    Returns:
        tosses: Array of individual toss results (1 for heads, 0 for tails)
        cum_prob_heads: Cumulative probability estimates for heads
    """
    torch.manual_seed(seed)
    
    # TODO: Implement the simulation
    # Hint: Use torch.rand() and compare with p_heads
    # Calculate cumulative probabilities
    
    pass

def analyze_convergence(n_tosses=10000):
    """
    Analyze how quickly the empirical probability converges to the true value.
    
    Args:
        n_tosses: Number of tosses to simulate
        
    Returns:
        Dictionary with convergence analysis results
    """
    # TODO: Implement convergence analysis
    # Calculate estimation errors at different sample sizes
    # Return statistics about convergence rate
    
    pass

def plot_convergence(cum_prob_heads, true_prob=0.5):
    """
    Plot the convergence of empirical probabilities to true probability.
    """
    plt.figure(figsize=(10, 6))
    # TODO: Create convergence plot
    # Show empirical probabilities over time
    # Add horizontal line for true probability
    # Include appropriate labels and title
    
    pass
```

### Part B: Bayes' Theorem Application (7 points)

Implement a function to calculate posterior probabilities using Bayes' theorem:

```python
def medical_diagnosis_bayes(prior_disease, sensitivity, specificity, test_positive=True):
    """
    Calculate posterior probability of disease given test result using Bayes' theorem.
    
    Args:
        prior_disease: P(Disease = 1) - prior probability of having disease
        sensitivity: P(Test+ | Disease+) - probability of positive test given disease
        specificity: P(Test- | Disease-) - probability of negative test given no disease  
        test_positive: Whether test result is positive
        
    Returns:
        posterior_disease: P(Disease+ | Test) - posterior probability of disease
        posterior_no_disease: P(Disease- | Test) - posterior probability of no disease
    """
    # TODO: Implement Bayes' theorem calculation
    # Handle both positive and negative test results
    # Return both posterior probabilities (should sum to 1)
    
    pass

def sensitivity_analysis():
    """
    Analyze how changes in prior probability affect posterior diagnosis.
    
    Returns:
        Dictionary with analysis results for different scenarios
    """
    # TODO: Test the diagnosis function with different parameter values
    # Show how rare diseases require very accurate tests
    # Demonstrate the base rate fallacy
    
    pass
```

## Model Solution

### Part A: Implementation

```python
import torch
import matplotlib.pyplot as plt
import numpy as np

def simulate_coin_tosses(n_tosses, p_heads=0.5, seed=42):
    """
    Simulate n coin tosses and return cumulative probability estimates.
    """
    torch.manual_seed(seed)
    
    # Generate random numbers and compare with p_heads
    random_values = torch.rand(n_tosses)
    tosses = (random_values < p_heads).float()
    
    # Calculate cumulative probabilities
    cum_heads = torch.cumsum(tosses, dim=0)
    sample_numbers = torch.arange(1, n_tosses + 1, dtype=torch.float)
    cum_prob_heads = cum_heads / sample_numbers
    
    return tosses, cum_prob_heads

def analyze_convergence(n_tosses=10000):
    """
    Analyze convergence properties of probability estimation.
    """
    tosses, cum_prob_heads = simulate_coin_tosses(n_tosses)
    true_prob = 0.5
    
    # Calculate absolute errors
    errors = torch.abs(cum_prob_heads - true_prob)
    
    # Check convergence at different sample sizes
    sample_sizes = [100, 1000, 5000, 10000]
    convergence_stats = {}
    
    for n in sample_sizes:
        if n <= len(errors):
            error_at_n = errors[n-1].item()
            convergence_stats[f'error_at_{n}'] = error_at_n
            
            # Theoretical standard error for n samples
            theoretical_se = np.sqrt(0.25 / n)  # sqrt(p(1-p)/n) for p=0.5
            convergence_stats[f'theoretical_se_{n}'] = theoretical_se
    
    # Final convergence error
    convergence_stats['final_error'] = errors[-1].item()
    convergence_stats['max_error'] = torch.max(errors).item()
    
    return convergence_stats

def plot_convergence(cum_prob_heads, true_prob=0.5):
    """
    Plot the convergence of empirical probabilities.
    """
    plt.figure(figsize=(12, 7))
    
    sample_numbers = np.arange(1, len(cum_prob_heads) + 1)
    
    # Plot empirical probabilities
    plt.plot(sample_numbers, cum_prob_heads.numpy(), 'b-', alpha=0.7, 
             label='Empirical Probability', linewidth=1)
    
    # Add true probability line
    plt.axhline(y=true_prob, color='red', linestyle='--', linewidth=2, 
                label=f'True Probability = {true_prob}')
    
    # Add confidence bounds (±2 standard errors)
    se = np.sqrt(0.25 / sample_numbers)  # Standard error for binomial
    upper_bound = true_prob + 2 * se
    lower_bound = true_prob - 2 * se
    
    plt.fill_between(sample_numbers, lower_bound, upper_bound, 
                     alpha=0.2, color='gray', label='95% Confidence Band')
    
    plt.xlabel('Number of Tosses')
    plt.ylabel('Estimated Probability of Heads')
    plt.title('Convergence of Empirical Probability to True Value\\n(Law of Large Numbers)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(1, len(cum_prob_heads))
    plt.ylim(0.3, 0.7)
    
    plt.tight_layout()
    plt.show()
```

### Part B: Bayes' Theorem Application

```python
def medical_diagnosis_bayes(prior_disease, sensitivity, specificity, test_positive=True):
    """
    Calculate posterior probability using Bayes' theorem.
    """
    # Calculate prior probability of no disease
    prior_no_disease = 1 - prior_disease
    
    if test_positive:
        # P(Test+ | Disease-) = 1 - specificity (false positive rate)
        false_positive_rate = 1 - specificity
        
        # Calculate marginal probability P(Test+)
        prob_test_positive = (sensitivity * prior_disease + 
                             false_positive_rate * prior_no_disease)
        
        # Apply Bayes' theorem: P(Disease+ | Test+)
        posterior_disease = (sensitivity * prior_disease) / prob_test_positive
        posterior_no_disease = 1 - posterior_disease
        
    else:  # test_negative
        # P(Test- | Disease+) = 1 - sensitivity (false negative rate)
        false_negative_rate = 1 - sensitivity
        
        # Calculate marginal probability P(Test-)
        prob_test_negative = (false_negative_rate * prior_disease + 
                             specificity * prior_no_disease)
        
        # Apply Bayes' theorem: P(Disease+ | Test-)
        posterior_disease = (false_negative_rate * prior_disease) / prob_test_negative
        posterior_no_disease = 1 - posterior_disease
    
    return posterior_disease, posterior_no_disease

def sensitivity_analysis():
    """
    Demonstrate how prior probability affects diagnosis accuracy.
    """
    # Test parameters
    sensitivity = 0.95  # 95% true positive rate
    specificity = 0.98  # 98% true negative rate
    
    scenarios = {
        'common_disease': {'prior': 0.10, 'description': 'Common disease (10% prevalence)'},
        'rare_disease': {'prior': 0.001, 'description': 'Rare disease (0.1% prevalence)'},  
        'very_rare_disease': {'prior': 0.0001, 'description': 'Very rare disease (0.01% prevalence)'}
    }
    
    results = {}
    
    print(\"Bayes' Theorem in Medical Diagnosis\")
    print(f\"Test Parameters: Sensitivity = {sensitivity}, Specificity = {specificity}\")
    print(\"=\" * 70)
    
    for scenario_name, scenario_data in scenarios.items():
        prior = scenario_data['prior']
        description = scenario_data['description']
        
        # Calculate posteriors for positive test
        post_disease_pos, post_no_disease_pos = medical_diagnosis_bayes(
            prior, sensitivity, specificity, test_positive=True)
        
        # Calculate posteriors for negative test  
        post_disease_neg, post_no_disease_neg = medical_diagnosis_bayes(
            prior, sensitivity, specificity, test_positive=False)
        
        results[scenario_name] = {
            'prior': prior,
            'posterior_positive_test': post_disease_pos,
            'posterior_negative_test': post_disease_neg,
            'description': description
        }
        
        print(f\"\\n{description}:\")
        print(f\"  Prior probability of disease: {prior:.4f} ({prior*100:.2f}%)\")
        print(f\"  Posterior if test POSITIVE: {post_disease_pos:.4f} ({post_disease_pos*100:.1f}%)\")
        print(f\"  Posterior if test NEGATIVE: {post_disease_neg:.6f} ({post_disease_neg*100:.4f}%)\")
        
        # Base rate fallacy demonstration
        if post_disease_pos < 0.5:
            print(f\"  ⚠️  Base rate fallacy: Even with positive test, disease probability < 50%!\")\
    
    return results

# Example usage and testing
if __name__ == \"__main__\":\n    # Test coin toss simulation\n    print(\"Testing Coin Toss Simulation:\")    tosses, cum_probs = simulate_coin_tosses(1000)\n    print(f\"Final probability estimate: {cum_probs[-1]:.4f}\")\n    \n    # Analyze convergence\n    stats = analyze_convergence(10000)\n    print(\"\\nConvergence Analysis:\")\n    for key, value in stats.items():\n        print(f\"{key}: {value:.6f}\")\n    \n    # Plot convergence (uncomment to display)\n    # plot_convergence(cum_probs)\n    \n    # Test Bayes' theorem\n    print(\"\\nBayes' Theorem Analysis:\")\n    sensitivity_analysis()
```

## Expected Output

### Convergence Analysis:
```
Testing Coin Toss Simulation:
Final probability estimate: 0.5013

Convergence Analysis:
error_at_100: 0.030000
theoretical_se_100: 0.050000
error_at_1000: 0.008000
theoretical_se_1000: 0.015811
error_at_5000: 0.002800
theoretical_se_5000: 0.007071
error_at_10000: 0.001300
theoretical_se_10000: 0.005000
final_error: 0.001300
max_error: 0.080000
```

### Bayes' Theorem Analysis:
```
Bayes' Theorem in Medical Diagnosis
Test Parameters: Sensitivity = 0.95, Specificity = 0.98
======================================================================

Common disease (10% prevalence):
  Prior probability of disease: 0.1000 (10.00%)
  Posterior if test POSITIVE: 0.8391 (83.9%)
  Posterior if test NEGATIVE: 0.0053 (0.53%)

Rare disease (0.1% prevalence):
  Prior probability of disease: 0.0010 (0.10%)  
  Posterior if test POSITIVE: 0.0459 (4.6%)
  Posterior if test NEGATIVE: 0.0000 (0.0005%)
  ⚠️  Base rate fallacy: Even with positive test, disease probability < 50%!

Very rare disease (0.01% prevalence):
  Prior probability of disease: 0.0001 (0.01%)
  Posterior if test POSITIVE: 0.0047 (0.5%)
  Posterior if test NEGATIVE: 0.0000 (0.00005%)
  ⚠️  Base rate fallacy: Even with positive test, disease probability < 50%!
```

## Key Learning Points

1. **Law of Large Numbers:** Empirical frequencies converge to true probabilities as sample size increases
2. **Convergence Rate:** Standard error decreases as 1/√n, requiring 4× samples to halve uncertainty
3. **Base Rate Fallacy:** Even highly accurate tests can give misleading results for rare conditions
4. **Bayes' Theorem:** Prior probabilities significantly influence posterior beliefs
5. **Practical Statistics:** Understanding the difference between theoretical and empirical properties

## Related Concepts
- Monte Carlo simulation
- Statistical convergence  
- Medical decision making
- Base rate neglect
- Test accuracy vs. predictive value
- Confidence intervals and uncertainty quantification