# Question 4: Sigmoid Function Properties

## Question Details
- **Question Number:** 4
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Understand basic properties of the sigmoid activation function
- **Estimated Time:** 3 minutes

## Question Text
What is the output range of the sigmoid activation function?

**A)** (-∞, ∞)
**B)** (-1, 1)
**C)** (0, 1)
**D)** [0, ∞)

## Correct Answer
**C) (0, 1)**

## Detailed Explanation

**Correct Answer (C):** The sigmoid function has an output range of (0, 1).

The sigmoid function is defined as:
```
sigmoid(x) = 1 / (1 + exp(-x))
```

**Mathematical analysis:**
- As x → ∞: exp(-x) → 0, so sigmoid(x) → 1/(1+0) = 1
- As x → -∞: exp(-x) → ∞, so sigmoid(x) → 1/∞ = 0
- For any finite x: exp(-x) > 0, so sigmoid(x) is always between 0 and 1
- The function never actually reaches 0 or 1, hence the open interval (0, 1)

**Why other options are incorrect:**
- **A)** This is the range for linear functions or ReLU-like functions
- **B)** This is the range for tanh function: (-1, 1)
- **D)** This is the range for ReLU function: [0, ∞)

**Practical implications:**
- Output can be interpreted as probabilities for binary classification
- S-shaped curve provides smooth transitions
- Zero-centered around x = 0 (output = 0.5)

## Related Concepts
- Activation function ranges
- Sigmoid function properties
- Probability interpretation
- Binary classification

## References
Section 5.1.2.2: Sigmoid Function