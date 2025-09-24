# Question 3: Foundational - Fill in the Blank

**Difficulty Level:** Easy
**Question Type:** Fill in the Blank
**Learning Objective:** Test knowledge of Xavier initialization formula
**Estimated Time:** 2 minutes

## Question

The Xavier initialization method suggests setting the variance of weight parameters to σ² = _____________ where n_in is the number of input connections and n_out is the number of output connections to a layer.

A) 2/(n_in + n_out)
B) 1/(n_in × n_out)
C) √(n_in + n_out)
D) (n_in + n_out)/2

## Correct Answer
**A) 2/(n_in + n_out)**

## Explanation

**Correct Answer (A):** The Xavier initialization sets the variance to σ² = 2/(n_in + n_out). This formula represents a compromise between two competing requirements:

1. **Forward propagation stability:** Requires n_in × σ² = 1 to maintain constant variance
2. **Backward propagation stability:** Requires n_out × σ² = 1 to prevent gradient explosion/vanishing

Since we cannot satisfy both conditions simultaneously, Xavier initialization uses the average: ½(n_in + n_out) × σ² = 1, which gives σ² = 2/(n_in + n_out).

**Mathematical Derivation:**
- For forward pass: Var[output] = n_in × σ² × γ² (where γ² is input variance)
- For backward pass: Var[gradient] = n_out × σ² × gradient variance
- Compromise: σ = √(2/(n_in + n_out))

**Incorrect Options:**
- **B)** Would make variance too small for most layer sizes
- **C)** This is a standard deviation, not variance, and grows with layer size
- **D)** This is the denominator without the factor of 2

**Related Concepts:**
- Variance preservation
- Forward/backward propagation
- Parameter initialization strategies
- Numerical stability

**Reference:** Section 5.4.2.2 provides the complete mathematical derivation of this formula.