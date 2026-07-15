# Question 16: Convergence Analysis Debugging

## Question Details
- **Question Number**: 16
- **Question Type**: Coding Exercise (Advanced Debugging)
- **Difficulty Level**: Hard (Coding - Basic to Hard range)
- **Learning Objective**: Debug complex probabilistic code and analyze convergence behavior
- **Estimated Time**: 35 minutes
- **Bloom's Taxonomy Level**: Analyze/Evaluate/Create

## Question Text

You are working on a machine learning research project that studies the convergence behavior of different probability estimators. A colleague has implemented a system to compare various estimation methods, but the code contains several bugs and produces incorrect results. Your task is to debug the code, fix the issues, and provide analysis of the convergence patterns.

**Part A (6 points):** Debug and fix the following code that compares different probability estimation methods:

```python
import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple

class ProbabilityEstimator:
    """Base class for probability estimation methods"""
    
    def __init__(self, true_prob: float):
        self.true_prob = true_prob
        self.estimates = []
        self.sample_sizes = []
    
    def update(self, new_samples: torch.Tensor) -> float:
        """Update estimate with new samples"""
        raise NotImplementedError
    
    def get_current_estimate(self) -> float:
        """Return current probability estimate"""
        return self.estimates[-1] if self.estimates else 0.0
    
    def reset(self):
        """Reset estimator state"""
        self.estimates = []
        self.sample_sizes = []

class SimpleFrequentist(ProbabilityEstimator):
    """Simple frequency-based estimator"""
    
    def __init__(self, true_prob: float):
        super().__init__(true_prob)
        self.total_successes = 0
        self.total_samples = 0
    
    def update(self, new_samples: torch.Tensor) -> float:
        successes = torch.sum(new_samples > 0.5)  # Counts 1.0 values from Bernoulli samples
        self.total_successes += successes
        self.total_samples += len(new_samples)
        
        # BUG: Probability calculation issue
        current_estimate = self.total_successes / self.total_samples  # BUG 1
        self.estimates.append(current_estimate)
        self.sample_sizes.append(self.total_samples)
        
        return current_estimate

class BayesianEstimator(ProbabilityEstimator):
    """Bayesian estimator with Beta prior"""
    
    def __init__(self, true_prob: float, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        super().__init__(true_prob)
        self.alpha = alpha_prior
        self.beta = beta_prior
        self.alpha_posterior = alpha_prior
        self.beta_posterior = beta_prior
    
    def update(self, new_samples: torch.Tensor) -> float:
        # BUG: Issues with Bayesian update
        successes = torch.sum(new_samples == 1).float()  # Correct
        failures = len(new_samples) - successes
        
        # Update posterior parameters
        self.alpha_posterior += successes
        self.beta_posterior = failures  # BUG 2: Should be +=
        
        # BUG: Incorrect posterior mean calculation
        current_estimate = self.alpha_posterior / self.beta_posterior  # BUG 3
        self.estimates.append(current_estimate.item())
        self.sample_sizes.append(len(self.estimates) * 100)  # BUG 4
        
        return current_estimate.item()

class MovingAverage(ProbabilityEstimator):
    """Moving average estimator"""
    
    def __init__(self, true_prob: float, window_size: int = 1000):
        super().__init__(true_prob)
        self.window_size = window_size
        self.recent_samples = []
    
    def update(self, new_samples: torch.Tensor) -> float:
        # Add new samples to recent samples
        self.recent_samples.extend(new_samples.tolist())
        
        # BUG: Window management issue
        if len(self.recent_samples) > self.window_size:
            self.recent_samples = self.recent_samples[:self.window_size]  # BUG 5
        
        # Calculate moving average
        current_estimate = sum(self.recent_samples) / len(self.recent_samples)
        self.estimates.append(current_estimate)
        self.sample_sizes.append(len(self.estimates) * 100)  # BUG 6
        
        return current_estimate

def run_convergence_study(true_prob: float = 0.3, 
                         max_samples: int = 10000,
                         batch_size: int = 100) -> Dict[str, ProbabilityEstimator]:
    """Run convergence study comparing different estimators"""
    
    # Initialize estimators
    estimators = {
        'Frequentist': SimpleFrequentist(true_prob),
        'Bayesian': BayesianEstimator(true_prob, alpha_prior=2.0, beta_prior=5.0),
        'Moving Average': MovingAverage(true_prob, window_size=1000)
    }
    
    # Generate true data stream
    torch.manual_seed(42)  # For reproducibility
    all_samples = torch.rand(max_samples) < true_prob  # Generate Bernoulli samples
    
    # Process in batches
    for i in range(0, max_samples, batch_size):
        batch = all_samples[i:i+batch_size]
        
        for name, estimator in estimators.items():
            try:
                estimator.update(batch.float())  # Convert to float for calculations
            except Exception as e:
                print(f"Error in {name}: {e}")
                break
    
    return estimators

def plot_convergence_comparison(estimators: Dict[str, ProbabilityEstimator], 
                               true_prob: float):
    """Plot convergence comparison - this function has bugs too"""
    plt.figure(figsize=(12, 8))
    
    colors = ['blue', 'red', 'green']
    
    for i, (name, estimator) in enumerate(estimators.items()):
        # BUG: Plotting issues
        plt.plot(estimator.sample_sizes, estimator.estimates,  # BUG 7
                label=name, color=colors[i], alpha=0.8)
    
    # Plot true probability line
    plt.axhline(y=true_prob, color='black', linestyle='--', 
                linewidth=2, label='True Probability')
    
    plt.xlabel('Sample Size')
    plt.ylabel('Probability Estimate')
    plt.title('Convergence Comparison: Different Probability Estimators')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)  # ylim(0,1) is correct for probabilities
    plt.show()

# Test the buggy code
estimators = run_convergence_study()
plot_convergence_comparison(estimators, 0.3)
```

**Part B (3 points):** After fixing the code, analyze the convergence behavior and explain:
1. Which estimator converges fastest and why?
2. How does the Bayesian prior affect convergence?
3. What are the trade-offs of the moving average approach?

**Part C (2 points):** Propose one additional estimator that could be useful for this comparison and implement it with proper error handling.

## Correct Answer

### Part A: Debugged Code

```python
import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple

class ProbabilityEstimator:
    """Base class for probability estimation methods"""
    
    def __init__(self, true_prob: float):
        self.true_prob = true_prob
        self.estimates = []
        self.sample_sizes = []
    
    def update(self, new_samples: torch.Tensor) -> float:
        """Update estimate with new samples"""
        raise NotImplementedError
    
    def get_current_estimate(self) -> float:
        """Return current probability estimate"""
        return self.estimates[-1] if self.estimates else 0.0
    
    def reset(self):
        """Reset estimator state"""
        self.estimates = []
        self.sample_sizes = []

class SimpleFrequentist(ProbabilityEstimator):
    """Simple frequency-based estimator"""
    
    def __init__(self, true_prob: float):
        super().__init__(true_prob)
        self.total_successes = 0.0  # Use float to avoid integer division issues
        self.total_samples = 0
    
    def update(self, new_samples: torch.Tensor) -> float:
        # new_samples are 0.0/1.0 Bernoulli floats; > 0.5 and direct sum are equivalent here
        successes = torch.sum(new_samples).item()  # .item() to get Python scalar
        self.total_successes += successes
        self.total_samples += len(new_samples)
        
        # FIX BUG 1: Handle division by zero and ensure float division
        if self.total_samples > 0:
            current_estimate = self.total_successes / self.total_samples
        else:
            current_estimate = 0.0
            
        self.estimates.append(current_estimate)
        self.sample_sizes.append(self.total_samples)
        
        return current_estimate

class BayesianEstimator(ProbabilityEstimator):
    """Bayesian estimator with Beta prior"""
    
    def __init__(self, true_prob: float, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        super().__init__(true_prob)
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.alpha_posterior = alpha_prior
        self.beta_posterior = beta_prior
        self.total_samples_seen = 0
    
    def update(self, new_samples: torch.Tensor) -> float:
        successes = torch.sum(new_samples).float()
        failures = len(new_samples) - successes
        self.total_samples_seen += len(new_samples)
        
        # FIX BUG 2: Should accumulate failures, not replace
        self.alpha_posterior += successes
        self.beta_posterior += failures  # FIXED: += instead of =
        
        # FIX BUG 3: Beta distribution mean is α/(α+β), not α/β
        current_estimate = self.alpha_posterior / (self.alpha_posterior + self.beta_posterior)
        
        self.estimates.append(current_estimate.item())
        # FIX BUG 4: Use actual total samples seen
        self.sample_sizes.append(self.total_samples_seen)
        
        return current_estimate.item()

class MovingAverage(ProbabilityEstimator):
    """Moving average estimator"""
    
    def __init__(self, true_prob: float, window_size: int = 1000):
        super().__init__(true_prob)
        self.window_size = window_size
        self.recent_samples = []
        self.total_samples_seen = 0
    
    def update(self, new_samples: torch.Tensor) -> float:
        # Add new samples to recent samples
        self.recent_samples.extend(new_samples.tolist())
        self.total_samples_seen += len(new_samples)
        
        # FIX BUG 5: Keep most recent samples, not oldest
        if len(self.recent_samples) > self.window_size:
            # Keep the most recent window_size samples
            self.recent_samples = self.recent_samples[-self.window_size:]
        
        # Calculate moving average
        if len(self.recent_samples) > 0:
            current_estimate = sum(self.recent_samples) / len(self.recent_samples)
        else:
            current_estimate = 0.0
            
        self.estimates.append(current_estimate)
        # FIX BUG 6: Use actual total samples seen
        self.sample_sizes.append(self.total_samples_seen)
        
        return current_estimate

def run_convergence_study(true_prob: float = 0.3, 
                         max_samples: int = 10000,
                         batch_size: int = 100) -> Dict[str, ProbabilityEstimator]:
    """Run convergence study comparing different estimators"""
    
    # Initialize estimators
    estimators = {
        'Frequentist': SimpleFrequentist(true_prob),
        'Bayesian': BayesianEstimator(true_prob, alpha_prior=2.0, beta_prior=5.0),
        'Moving Average': MovingAverage(true_prob, window_size=1000)
    }
    
    # Generate true data stream
    torch.manual_seed(42)  # For reproducibility
    all_samples = (torch.rand(max_samples) < true_prob).float()  # Bernoulli samples as float
    
    # Process in batches
    for i in range(0, max_samples, batch_size):
        batch = all_samples[i:i+batch_size]
        
        for name, estimator in estimators.items():
            try:
                estimator.update(batch)
            except Exception as e:
                print(f"Error in {name}: {e}")
                # Don't break, continue with other estimators
                continue
    
    return estimators

def plot_convergence_comparison(estimators: Dict[str, ProbabilityEstimator], 
                               true_prob: float):
    """Plot convergence comparison"""
    plt.figure(figsize=(14, 10))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    # Main convergence plot
    plt.subplot(2, 1, 1)
    for i, (name, estimator) in enumerate(estimators.items()):
        # FIX BUG 7: Ensure both arrays have same length and handle empty estimates
        if len(estimator.estimates) > 0 and len(estimator.sample_sizes) > 0:
            plt.plot(estimator.sample_sizes, estimator.estimates,
                    label=name, color=colors[i % len(colors)], alpha=0.8, linewidth=2)
    
    # Plot true probability line
    plt.axhline(y=true_prob, color='black', linestyle='--', 
                linewidth=2, label='True Probability')
    
    plt.xlabel('Sample Size')
    plt.ylabel('Probability Estimate')
    plt.title('Convergence Comparison: Different Probability Estimators')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)  # ylim(0,1) is correct for probability estimates
    
    # Error plot (distance from true probability)
    plt.subplot(2, 1, 2)
    for i, (name, estimator) in enumerate(estimators.items()):
        if len(estimator.estimates) > 0:
            errors = [abs(est - true_prob) for est in estimator.estimates]
            plt.plot(estimator.sample_sizes, errors,
                    label=f'{name} Error', color=colors[i % len(colors)], alpha=0.8)
    
    plt.xlabel('Sample Size')
    plt.ylabel('Absolute Error')
    plt.title('Convergence Error Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better error visualization
    
    plt.tight_layout()
    plt.show()
    
    # Print final estimates
    print("\nFinal Estimates:")
    print(f"True Probability: {true_prob:.4f}")
    for name, estimator in estimators.items():
        if estimator.estimates:
            final_est = estimator.estimates[-1]
            error = abs(final_est - true_prob)
            print(f"{name:15s}: {final_est:.4f} (error: {error:.4f})")

# Test the fixed code
print("Running convergence study...")
estimators = run_convergence_study(true_prob=0.3, max_samples=10000, batch_size=100)
plot_convergence_comparison(estimators, 0.3)
```

**Bug Summary (7 genuine bugs):**
1. **BUG 1**: Integer division and no zero-division protection in `SimpleFrequentist`
2. **BUG 2**: Replaced instead of accumulated failures in Bayesian update (`=` instead of `+=`)
3. **BUG 3**: Incorrect Beta distribution mean formula (`α/β` instead of `α/(α+β)`)
4. **BUG 4**: Incorrect sample size tracking for Bayesian estimator (`len(estimates)*100` instead of actual samples seen)
5. **BUG 5**: Kept oldest samples instead of most recent for moving average (`[:window]` instead of `[-window:]`)
6. **BUG 6**: Incorrect sample size tracking for moving average (`len(estimates)*100` instead of actual samples seen)
7. **BUG 7**: Potential array length mismatch in plotting (no guard for empty estimate lists)

**Note — not bugs:**
- The `> 0.5` threshold in the original `SimpleFrequentist` is not a genuine bug: `run_convergence_study` passes `batch.float()` where each value is exactly `0.0` or `1.0`, so `> 0.5` correctly identifies successes (equivalent to `== 1.0`).
- `plt.ylim(0, 1)` is the correct and standard choice for a probability plot; it does not cut off any valid estimate.

### Part B: Convergence Analysis

**1. Which estimator converges fastest and why?**

**Answer: The Bayesian estimator typically converges fastest to a stable estimate.**

**Reasoning:**
- **Prior information**: Starts with informative prior (α=2, β=5) that biases initial estimates toward p≈0.29
- **Stabilizing effect**: Prior acts as "virtual samples" that reduce early variance
- **Smooth updates**: Each new batch provides smaller, more stable updates to the posterior
- **Mathematical advantage**: Beta-Binomial conjugacy provides optimal updates

**Frequentist estimator:**
- Starts from 0 (or first batch result) and must "learn" from scratch
- More volatile in early stages due to small sample effects
- Eventually converges to true value but with higher initial variance

**2. How does the Bayesian prior affect convergence?**

**Prior Effects:**
- **Initial bias**: Prior α=2, β=5 suggests initial belief that p ≈ 2/(2+5) = 0.286
- **Convergence speed**: Strong priors lead to faster apparent convergence but may be biased if wrong
- **Sample efficiency**: Prior acts as additional "pseudo-samples", effectively giving the Bayesian estimator a head start
- **Robustness**: Well-chosen priors can improve performance with limited data

**Trade-offs:**
- **Good prior**: Accelerates convergence and improves small-sample performance
- **Bad prior**: Can slow convergence to true value and introduce persistent bias
- **Prior strength**: Strong priors (high α+β) have more influence but are slower to adapt

**3. What are the trade-offs of the moving average approach?**

**Advantages:**
- **Adaptability**: Quickly adapts to changing probabilities (non-stationary environments)
- **Recent focus**: Emphasizes recent data, useful for time-varying parameters
- **Memory efficiency**: Fixed memory footprint regardless of total samples
- **Robustness**: Less affected by early outliers or initialization

**Disadvantages:**
- **Information loss**: Discards potentially valuable historical data
- **Higher variance**: Smaller effective sample size leads to more noise
- **Slower convergence**: May converge more slowly than methods using all data
- **Window sensitivity**: Performance heavily depends on window size choice

**Convergence characteristics:**
- **Oscillatory**: Tends to oscillate around true value more than other methods
- **Parameter-dependent**: Window size creates bias-variance trade-off
- **Environment-specific**: Best for non-stationary problems, suboptimal for stationary ones

### Part C: Additional Estimator Implementation

```python
class ExponentiallyWeightedAverage(ProbabilityEstimator):
    """Exponentially Weighted Moving Average (EWMA) estimator"""
    
    def __init__(self, true_prob: float, decay_factor: float = 0.99):
        super().__init__(true_prob)
        self.decay_factor = decay_factor  # Should be between 0 and 1
        self.current_estimate = None
        self.total_samples_seen = 0
        
        # Validate parameters
        if not (0 < decay_factor < 1):
            raise ValueError(f"Decay factor must be between 0 and 1, got {decay_factor}")
    
    def update(self, new_samples: torch.Tensor) -> float:
        """Update estimate using exponential weighting"""
        try:
            if len(new_samples) == 0:
                return self.get_current_estimate()
            
            # Calculate batch average
            batch_average = torch.mean(new_samples).item()
            self.total_samples_seen += len(new_samples)
            
            if self.current_estimate is None:
                # Initialize with first batch
                self.current_estimate = batch_average
            else:
                # Exponentially weighted update
                # New estimate = decay * old_estimate + (1 - decay) * new_data
                self.current_estimate = (self.decay_factor * self.current_estimate + 
                                       (1 - self.decay_factor) * batch_average)
            
            self.estimates.append(self.current_estimate)
            self.sample_sizes.append(self.total_samples_seen)
            
            return self.current_estimate
            
        except Exception as e:
            print(f"Error in ExponentiallyWeightedAverage.update: {e}")
            # Return previous estimate or 0 if no previous estimate
            return self.get_current_estimate()
    
    def get_effective_sample_size(self) -> float:
        """Calculate effective sample size for EWMA"""
        if self.decay_factor == 0:
            return 1.0
        return (1 - self.decay_factor) / (1 - self.decay_factor ** len(self.estimates))

# Updated run_convergence_study function to include new estimator
def run_extended_convergence_study(true_prob: float = 0.3, 
                                  max_samples: int = 10000,
                                  batch_size: int = 100) -> Dict[str, ProbabilityEstimator]:
    """Run extended convergence study with additional estimator"""
    
    estimators = {
        'Frequentist': SimpleFrequentist(true_prob),
        'Bayesian': BayesianEstimator(true_prob, alpha_prior=2.0, beta_prior=5.0),
        'Moving Average': MovingAverage(true_prob, window_size=1000),
        'EWMA (α=0.99)': ExponentiallyWeightedAverage(true_prob, decay_factor=0.99),
        'EWMA (α=0.95)': ExponentiallyWeightedAverage(true_prob, decay_factor=0.95)
    }
    
    torch.manual_seed(42)
    all_samples = (torch.rand(max_samples) < true_prob).float()
    
    for i in range(0, max_samples, batch_size):
        batch = all_samples[i:i+batch_size]
        
        for name, estimator in estimators.items():
            try:
                estimator.update(batch)
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue
    
    return estimators

# Test the extended system
print("\nRunning extended convergence study...")
all_estimators = run_extended_convergence_study()
plot_convergence_comparison(all_estimators, 0.3)
```

**EWMA Estimator Properties:**
- **Adaptable**: More responsive to recent changes than simple moving average
- **Memory efficient**: Only stores current estimate, not historical samples
- **Parameter tunable**: Decay factor controls responsiveness vs. stability trade-off
- **Robust error handling**: Gracefully handles edge cases and errors
- **Mathematically principled**: Based on established time series analysis methods

## Detailed Explanation

**Learning Objectives Achieved:**
1. **Debugging Skills**: Identified and fixed multiple types of bugs (mathematical, logical, implementation)
2. **Algorithm Understanding**: Demonstrated knowledge of different probability estimation approaches
3. **Convergence Analysis**: Analyzed trade-offs between different estimation strategies
4. **Code Quality**: Implemented proper error handling and validation

**Key Debugging Techniques:**
- **Mathematical verification**: Checked formulas against theoretical definitions
- **Boundary condition testing**: Ensured code handles edge cases (empty arrays, division by zero)
- **Data flow analysis**: Traced data through the system to identify inconsistencies
- **Comparative analysis**: Used multiple methods to validate results

**Statistical Insights:**
- **Bias-variance trade-off**: Different estimators balance these competing objectives differently
- **Prior information value**: Demonstrated how prior knowledge can improve estimation
- **Adaptation vs. stability**: Moving averages adapt quickly but sacrifice long-term stability
- **Convergence rates**: Theoretical vs. practical convergence behavior

## Related Concepts/Topics
- Time series analysis and forecasting
- Online learning algorithms
- Bayesian statistics and conjugate priors
- Adaptive filtering and signal processing
- Statistical estimation theory
- Monte Carlo methods

## Industry Relevance
These debugging and analysis skills are crucial for:
- Data science model development and validation
- Real-time analytics and streaming data processing
- A/B testing and experimentation platforms
- Financial modeling and algorithmic trading
- Quality assurance in ML production systems
- Research and development in probabilistic modeling