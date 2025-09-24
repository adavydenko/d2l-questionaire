# Question 1: Basic Definitions

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Define and distinguish between empirical error and population error  
**Estimated Time:** 2 minutes

## Question
What is the key difference between empirical error ε_D(f) and population error ε(f) in classification?

A) Empirical error is calculated on the training set, while population error is calculated on the test set  
B) Empirical error is the fraction of misclassified instances in a specific dataset, while population error is the expected fraction of misclassifications over the entire underlying distribution  
C) Empirical error considers only binary classification, while population error works for multiclass problems  
D) Empirical error is always smaller than population error

## Correct Answer
B) Empirical error is the fraction of misclassified instances in a specific dataset, while population error is the expected fraction of misclassifications over the entire underlying distribution

## Explanation
**Correct Answer (B):** This captures the fundamental distinction. Empirical error ε_D(f) = (1/n)∑[i=1 to n] 1(f(x^(i)) ≠ y^(i)) is computed on a finite sample, while population error ε(f) = E_{(x,y)~P}[1(f(x) ≠ y)] is the expected error over the true underlying distribution.

**Why A is wrong:** Both can be calculated on training or test sets - the distinction is about finite sample vs. population expectation.

**Why C is wrong:** Both concepts apply equally to binary and multiclass classification.

**Why D is wrong:** The relationship between empirical and population error depends on the specific sample and can vary in either direction.

## Related Concepts
- Statistical estimation
- Probability distributions
- Expectation vs. sample statistics
- Generalization gap