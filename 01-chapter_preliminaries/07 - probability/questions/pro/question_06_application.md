# Question 6: Bayes' Theorem Application (HIV Testing Scenario)

## Question Details
- **Question Number**: 6
- **Question Type**: Multi-part Calculation
- **Difficulty Level**: Medium
- **Learning Objective**: Apply Bayes' theorem to real-world medical testing scenarios
- **Estimated Time**: 8 minutes
- **Bloom's Taxonomy Level**: Apply/Analyze

## Question Text

A machine learning model is being developed to assist with HIV screening. Based on medical literature, we know:

- Prior probability of having HIV: P(H = 1) = 0.15%
- Test sensitivity (true positive rate): P(D = 1 | H = 1) = 99.85%
- Test specificity (true negative rate): P(D = 0 | H = 0) = 99.95%

where H = 1 means "has HIV" and D = 1 means "test positive".

**Part A (3 points):** Calculate P(D = 1), the probability of testing positive.

**Part B (4 points):** Using Bayes' theorem, calculate P(H = 1 | D = 1), the probability of actually having HIV given a positive test result.

**Part C (3 points):** Interpret this result in the context of medical decision-making. What does this tell us about the reliability of a single positive test?

## Correct Answer

### Part A: P(D = 1) = 0.001997 or 0.1997%

**Calculation:**
Using the law of total probability:
P(D = 1) = P(D = 1 | H = 1) × P(H = 1) + P(D = 1 | H = 0) × P(H = 0)

First, find P(D = 1 | H = 0) = 1 - P(D = 0 | H = 0) = 1 - 0.9995 = 0.0005
And P(H = 0) = 1 - 0.0015 = 0.9985

P(D = 1) = (0.9985)(0.0015) + (0.0005)(0.9985)
P(D = 1) = 0.00149775 + 0.00049925 = 0.00199700 ≈ 0.001997

### Part B: P(H = 1 | D = 1) = 0.7500 or 75.00%

**Calculation using Bayes' theorem:**
P(H = 1 | D = 1) = P(D = 1 | H = 1) × P(H = 1) / P(D = 1)
P(H = 1 | D = 1) = (0.9985 × 0.0015) / 0.001997
P(H = 1 | D = 1) = 0.00149775 / 0.001997 ≈ 0.7500

### Part C: Interpretation
Despite the test being 99.85% sensitive and 99.95% specific, a positive result indicates a 75.00% probability of actually having HIV. This result occurs because:

1. **Low base rate**: HIV prevalence is very low (0.15%), so even rare false positives accumulate across the large non-HIV population
2. **High test accuracy**: Both sensitivity (99.85%) and specificity (99.95%) are very high, which is why the positive predictive value reaches 75%
3. **Clinical implication**: A 75% posterior probability is clinically significant, but confirmatory testing is still warranted before treatment decisions

## Detailed Explanation

**Key Insight**: This problem demonstrates how base rates (prior probabilities) dramatically affect diagnostic accuracy, even with highly accurate tests.

**Common Misconceptions**:
- Students often assume high sensitivity/specificity means high positive predictive value
- The "base rate fallacy" - ignoring prior probability in Bayesian reasoning

**Medical Decision Context**:
- Screening tests often have lower positive predictive values due to low disease prevalence
- Multiple testing strategies improve accuracy (as shown in the D2L.ai chapter)
- Risk-benefit analysis must consider false positive psychological impact

**Machine Learning Applications**:
- Anomaly detection in cybersecurity (low base rate of attacks)
- Fraud detection in financial transactions
- Medical AI diagnostic systems
- Quality control in manufacturing

**Extension**: Using two independent tests with P(H=1|D₁=1) ≈ 0.75 as the updated prior, applying Bayes' theorem a second time yields P(H = 1 | D₁ = 1, D₂ = 1) ≈ 99.98%, demonstrating how confirmatory testing dramatically increases diagnostic certainty.

## Related Concepts/Topics
- Sensitivity and specificity
- Positive and negative predictive values
- Base rate fallacy
- Medical decision theory
- ROC curves and AUC
- Conditional independence in sequential testing

## Industry Relevance
This type of analysis is crucial for:
- Medical AI systems requiring calibrated confidence
- Fraud detection systems with low fraud rates
- Anomaly detection where normal behavior is predominant
- A/B testing with low conversion rates
- Any classification problem with imbalanced classes