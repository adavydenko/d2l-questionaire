# Question 3: Basic Conditional Probability Calculation

## Question Details
- **Question Number**: 3
- **Question Type**: Short Answer (Calculation)
- **Difficulty Level**: Easy
- **Learning Objective**: Apply basic conditional probability formula
- **Estimated Time**: 4 minutes
- **Bloom's Taxonomy Level**: Apply

## Question Text

A machine learning model is trained to detect spam emails. From the training data, we know:
- P(Contains word "free") = 0.15
- P(Email is spam, Contains word "free") = 0.12
- P(Email is spam) = 0.25

**Calculate:** P(Contains word "free" | Email is spam)

Show your work using the conditional probability formula and interpret the result.

## Correct Answer

**Calculation:**
Using the conditional probability formula: P(B|A) = P(A,B) / P(A)

P(Contains "free" | Email is spam) = P(Email is spam, Contains "free") / P(Email is spam)

P(Contains "free" | Email is spam) = 0.12 / 0.25 = 0.48

**Answer: 0.48 or 48%**

## Detailed Explanation

**Step-by-step solution:**
1. Identify the conditional probability formula: P(B|A) = P(A,B) / P(A)
2. Map our variables:
   - A = "Email is spam"
   - B = "Contains word 'free'"
   - P(A,B) = P(Email is spam, Contains "free") = 0.12
   - P(A) = P(Email is spam) = 0.25
3. Substitute values: P(B|A) = 0.12 / 0.25 = 0.48

**Interpretation:**
This result means that 48% of spam emails contain the word "free". This is a useful feature for spam detection since it's much higher than the overall probability of emails containing "free" (15%).

**Machine Learning Context:**
This type of calculation is fundamental to:
- Feature selection in classification problems
- Naive Bayes classifiers
- Understanding conditional dependencies between features and target variables
- Computing feature importance based on conditional probabilities

**Verification Check:**
We can verify this makes sense: P(spam, "free") = 0.12 should be ≤ min(P(spam)=0.25, P("free")=0.15). Indeed, 0.12 ≤ 0.15 ✓

## Related Concepts/Topics
- Joint probability
- Bayes' theorem
- Feature correlation in ML
- Naive Bayes classifier
- Conditional independence
- Information theory

## Industry Relevance
Conditional probability calculations are essential for spam detection, recommendation systems, fraud detection, and any ML application where understanding feature-target relationships is crucial for model interpretability and feature engineering.