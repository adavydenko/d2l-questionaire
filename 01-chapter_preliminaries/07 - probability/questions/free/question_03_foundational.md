# Question 3: Independence Definition

**Difficulty Level:** Easy  
**Question Type:** Fill-in-the-blank  
**Learning Objective:** Test recall of mathematical definition of independence  
**Estimated Time:** 2 minutes  

## Question

Complete the mathematical definition of independence:

Two random variables A and B are independent (A ⊥ B) if and only if:

P(A, B) = __________ × __________

Alternatively, this can be expressed as: P(A|B) = __________

## Correct Answer

1. P(A, B) = **P(A)** × **P(B)**
2. P(A|B) = **P(A)**

## Detailed Explanation

### First Definition: Joint Probability Factorization
P(A, B) = P(A) × P(B) means that the joint probability of both events equals the product of their individual probabilities.

### Second Definition: Conditional Independence
P(A|B) = P(A) means that knowing event B occurred doesn't change the probability of event A.

### Why These Are Equivalent
From the definition of conditional probability:
- P(A|B) = P(A, B) / P(B)
- If A and B are independent: P(A|B) = P(A)
- Therefore: P(A) = P(A, B) / P(B)
- Rearranging: P(A, B) = P(A) × P(B)

## Related Concepts
- Conditional probability
- Joint probability distributions
- Conditional independence
- Factorization of probability distributions

## Practical Implication
In machine learning, independence assumptions allow us to simplify complex joint distributions and reduce computational complexity.