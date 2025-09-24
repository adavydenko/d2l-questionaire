# Question 5: Bayes' Theorem Application

**Difficulty Level:** Medium  
**Question Type:** Problem-solving  
**Learning Objective:** Apply Bayes' theorem to update probabilities with new evidence  
**Estimated Time:** 8 minutes  

## Question

A company develops a new spam detection algorithm. Based on testing:
- The algorithm correctly identifies 95% of spam emails (sensitivity)  
- The algorithm correctly identifies 98% of legitimate emails (specificity)
- In the company's email dataset, 30% of emails are spam

If the algorithm flags an email as spam, what is the probability that it actually is spam?

**Show your work using Bayes' theorem.**

## Correct Answer

**≈ 0.953 or 95.3%**

## Solution Steps

### Step 1: Define Events
- S = Email is spam
- D = Algorithm detects spam (flags as spam)

### Step 2: Given Information
- P(D|S) = 0.95 (sensitivity - correctly identifies spam)
- P(D'|S') = 0.98, so P(D|S') = 0.02 (false positive rate)
- P(S) = 0.30 (prior probability of spam)
- P(S') = 0.70 (prior probability of legitimate email)

### Step 3: Apply Bayes' Theorem
P(S|D) = P(D|S) × P(S) / P(D)

### Step 4: Calculate P(D) using Law of Total Probability
P(D) = P(D|S) × P(S) + P(D|S') × P(S')
P(D) = 0.95 × 0.30 + 0.02 × 0.70
P(D) = 0.285 + 0.014 = 0.299

### Step 5: Final Calculation
P(S|D) = (0.95 × 0.30) / 0.299
P(S|D) = 0.285 / 0.299 ≈ 0.953

## Interpretation

Even with a high-performing algorithm (95% sensitivity, 98% specificity), when an email is flagged as spam, there's approximately a 95.3% chance it actually is spam. The relatively high spam base rate (30%) helps improve the posterior probability.

## Related Concepts
- Bayes' theorem
- Prior and posterior probabilities
- Sensitivity and specificity
- False positive and false negative rates
- Base rate effect

## Real-world Applications
This type of analysis is crucial for:
- Medical diagnostic tests
- Security screening systems
- Machine learning classifier evaluation
- A/B testing interpretation