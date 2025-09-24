# Question 5: Basic Expectation Calculation

## Question Details
- **Question Number**: 5
- **Question Type**: Short Answer (Calculation)
- **Difficulty Level**: Easy
- **Learning Objective**: Calculate expectation of discrete random variables
- **Estimated Time**: 4 minutes
- **Bloom's Taxonomy Level**: Apply

## Question Text

A neural network's prediction confidence is modeled as a discrete random variable X with the following probability distribution:

| Confidence Level (X) | 0.1 | 0.3 | 0.6 | 0.9 |
|---------------------|-----|-----|-----|-----|
| P(X = x)            | 0.2 | 0.3 | 0.4 | 0.1 |

**Calculate:** E[X] (the expected confidence level)

Show your calculation using the expectation formula for discrete random variables.

## Correct Answer

**Calculation:**
Using the expectation formula: E[X] = Σ x × P(X = x)

E[X] = (0.1)(0.2) + (0.3)(0.3) + (0.6)(0.4) + (0.9)(0.1)
E[X] = 0.02 + 0.09 + 0.24 + 0.09
E[X] = 0.44

**Answer: 0.44 or 44%**

## Detailed Explanation

**Step-by-step solution:**
1. Apply the discrete expectation formula: E[X] = Σ x × P(X = x)
2. Multiply each confidence level by its probability:
   - Low confidence (0.1): 0.1 × 0.2 = 0.02
   - Medium-low confidence (0.3): 0.3 × 0.3 = 0.09
   - Medium-high confidence (0.6): 0.6 × 0.4 = 0.24
   - High confidence (0.9): 0.9 × 0.1 = 0.09
3. Sum all products: 0.02 + 0.09 + 0.24 + 0.09 = 0.44

**Interpretation:**
The expected confidence level is 44%, meaning that on average, this neural network operates with moderate confidence. This is lower than might be desired for high-stakes applications.

**Verification:**
- Check probabilities sum to 1: 0.2 + 0.3 + 0.4 + 0.1 = 1.0 ✓
- Result should be between min and max values: 0.1 ≤ 0.44 ≤ 0.9 ✓

**Machine Learning Context:**
Expected values are fundamental to:
- **Loss functions**: Expected loss over all possible outcomes
- **Model evaluation**: Expected accuracy, precision, recall
- **Risk assessment**: Expected false positive/negative rates
- **Optimization**: Gradient descent minimizes expected loss
- **Decision theory**: Expected utility maximization

**Practical Implications:**
A model with E[confidence] = 0.44 might need:
- Better training data or more training epochs
- Confidence calibration techniques
- Uncertainty quantification methods
- Threshold adjustment for decision-making

## Related Concepts/Topics
- Variance calculation
- Law of Large Numbers
- Expected loss minimization
- Model calibration
- Confidence intervals
- Risk-sensitive learning

## Industry Relevance
Expectation calculations are essential for model evaluation, risk assessment, A/B testing, and understanding average model behavior across different scenarios. Critical for production ML systems where understanding average performance is key.