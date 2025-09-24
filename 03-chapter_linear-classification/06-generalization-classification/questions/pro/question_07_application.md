# Question 7: Calculate Empirical Error

## Question Details
- **Question Number:** 7
- **Question Type:** Problem-solving (Calculation)
- **Difficulty Level:** Medium
- **Category:** Application (40%)
- **Estimated Time:** 8 minutes

## Learning Objective
Test ability to apply the empirical error formula to calculate model performance from given data.

## Question Text
A binary classifier is evaluated on a test set of 250 examples. The classifier's predictions and true labels are partially shown below:

```
Example | True Label (y) | Prediction (f(x)) | Correct?
1       | 1             | 1                | ✓
2       | 0             | 1                | ✗
3       | 1             | 1                | ✓
4       | 0             | 0                | ✓
5       | 1             | 0                | ✗
...
```

After evaluating all 250 examples, you find that the classifier made **incorrect predictions on exactly 47 examples**.

**Part A (3 points)**: Calculate the empirical error ϵD(f) for this classifier.

**Part B (2 points)**: If the true population error for this classifier is ϵ(f) = 0.20, is the empirical error higher or lower than the population error? What does this suggest about this particular test set?

## Correct Answer

### Part A:
ϵD(f) = (1/n) * Σ[i=1 to n] 1(f(x(i)) ≠ y(i))

Where:
- n = 250 (total test examples)
- Number of incorrect predictions = 47

ϵD(f) = 47/250 = 0.188 = 18.8%

### Part B:
The empirical error (18.8%) is **lower** than the population error (20.0%). This suggests that this particular test set may be slightly "easier" than the average case, or we're observing natural sampling variation. The empirical error is serving as an estimator of the population error, and some variation around the true value is expected.

## Detailed Explanation

### Mathematical Foundation:
The empirical error formula ϵD(f) = (1/n) * Σ[i=1 to n] 1(f(x(i)) ≠ y(i)) counts the fraction of misclassified examples in the dataset.

### Key Insights:
1. **Statistical Variation**: It's normal for empirical error to differ from population error
2. **Sample Size Effect**: With 250 examples, we expect some variation around the true error rate
3. **Unbiased Estimator**: Despite this difference, empirical error remains an unbiased estimator of population error

### Expected Standard Deviation:
Using σ = √[ϵ(f)(1-ϵ(f))] = √[0.20 × 0.80] = √0.16 = 0.4
Standard deviation of estimate ≈ 0.4/√250 ≈ 0.025 (2.5%)

The observed difference (1.2%) is well within one standard deviation, indicating normal sampling variation.

### Grading Rubric:
- **Part A**: 3 points for correct calculation, partial credit for correct setup but arithmetic errors
- **Part B**: 2 points for correct comparison and reasonable interpretation

## Related Concepts
- Statistical estimators
- Sampling variation
- Central Limit Theorem
- Confidence intervals
- Model evaluation metrics

## Reference to Course Material
Chapter section on "Empirical Error" mathematical formulation and examples.
