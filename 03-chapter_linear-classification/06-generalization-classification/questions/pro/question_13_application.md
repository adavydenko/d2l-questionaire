# Question 13: False Discovery Problem Analysis

## Question Details
- **Question Number:** 13
- **Question Type:** Case Study Analysis
- **Difficulty Level:** Medium
- **Category:** Application (40%)
- **Estimated Time:** 10 minutes

## Learning Objective
Test ability to analyze real-world scenarios involving false discovery and evaluate the reliability of reported ML results.

## Question Text
Read the following fictional research scenario and analyze the false discovery implications:

**Research Paper Summary:**
*"Novel Deep Architecture Achieves State-of-the-Art Performance"*

The authors report the following experimental process:
- Used a standard benchmark dataset with established train/test split
- Tried 47 different neural network architectures over 8 months
- Each architecture was evaluated on the test set to "verify progress"
- Selected the best-performing architecture (Architecture #31: 94.2% test accuracy)
- Fine-tuned hyperparameters using grid search, evaluating each combination on test set
- Final optimized model achieved 95.8% test accuracy
- Compared against 12 baseline methods, all evaluated on the same test set
- Claimed "statistically significant improvement" over previous best result (93.1%)

**Questions:**
1. **(4 points)** Calculate approximately how many times the test set was used for evaluation in this study.
2. **(3 points)** Explain why the claimed "statistically significant improvement" is problematic.
3. **(3 points)** If the true generalization performance of their final model is actually 93.5%, explain how they could have obtained the reported 95.8% through false discovery.

## Correct Answer

### 1. Test Set Usage Count:

**Architecture Selection:** 47 evaluations
**Hyperparameter Grid Search:** Assuming modest grid (e.g., 3 learning rates × 3 batch sizes × 2 optimizers = 18 combinations)
**Baseline Comparisons:** 12 evaluations
**Progress Verification:** Additional periodic evaluations (estimate ~20 over 8 months)

**Total:** Approximately **97+ test set evaluations**

### 2. Problems with "Statistical Significance" Claim:

**Multiple Testing Problem:**
- Performed ~97 statistical tests on the same data
- Without multiple testing correction, probability of false positive approaches certainty
- Each test has ~5% chance of false positive; with 97 tests, P(at least one false positive) ≈ 99%

**Selection Bias:**
- Chose best result from 47 architectures + hyperparameter combinations
- This is pure cherry-picking without proper statistical adjustment
- The "significance" test ignores that this was the best of many attempts

**Post-hoc Testing:**
- Statistical test was performed after seeing the results
- This invalidates traditional p-value interpretation

### 3. How False Discovery Could Explain Results:

**Statistical Fluctuation:**
- True performance: 93.5%
- Observed performance: 95.8%
- Difference: 2.3 percentage points

**Mechanism:**
- With ~97 evaluations, some models will perform above their true generalization by chance
- Standard deviation of test error ≈ 1-2% for typical test sets
- 2.3% improvement could easily occur by random variation
- Selecting the "best" result from many trials guarantees optimistic bias

**Example Calculation:**
If test set has 1000 examples and true accuracy is 93.5%, the standard deviation ≈ 0.78%. Observing 95.8% is about 3 standard deviations above mean - unlikely for single test but probable when selecting best of 97 attempts.

## Detailed Explanation

### The Multiple Testing Catastrophe:
This scenario demonstrates how repeated testing can completely invalidate statistical claims. Classical statistical theory assumes a single test, not selection from many attempts.

### Proper Statistical Corrections:
- **Bonferroni Correction**: Divide significance level by number of tests
- **Fresh Test Set**: Use new data for final evaluation
- **Cross-Validation**: Report average performance across multiple folds
- **Conservative Reporting**: Acknowledge multiple testing and report accordingly

### Real-World Prevalence:
This scenario mirrors many actual ML papers where:
- Extensive hyperparameter search occurs
- Multiple model architectures are tried
- Test sets are repeatedly accessed
- Best results are reported without acknowledging selection bias

### Red Flags for Readers:
- Unusually large claimed improvements
- Long development timelines with test set access
- Many compared methods on same test set
- Statistical claims without multiple testing acknowledgment

## Related Concepts
- Multiple hypothesis testing
- Selection bias
- P-hacking
- Reproducibility crisis
- Experimental design
- Statistical power

## Reference to Course Material
Chapter section on "False Discovery" and the problems arising from test set reuse in ML research.
