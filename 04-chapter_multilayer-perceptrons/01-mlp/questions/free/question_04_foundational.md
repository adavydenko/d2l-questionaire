# Question 4: Sigmoid vs Tanh Functions

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of basic properties of sigmoid and tanh activation functions

## Question

Which of the following statements about sigmoid and tanh activation functions is correct?

A) Sigmoid outputs values in range [-1, 1], while tanh outputs values in range [0, 1]  
B) Sigmoid outputs values in range [0, 1], while tanh outputs values in range [-1, 1]  
C) Both sigmoid and tanh output values in range [0, 1]  
D) Both sigmoid and tanh output values in range [-1, 1]

## Correct Answer
B) Sigmoid outputs values in range [0, 1], while tanh outputs values in range [-1, 1]

## Explanation

**Correct Answer (B):**

**Sigmoid function:**
- Formula: σ(x) = 1/(1 + exp(-x))
- Output range: (0, 1) - approaches 0 as x → -∞ and approaches 1 as x → +∞
- Never actually reaches 0 or 1, but gets arbitrarily close

**Tanh function:**
- Formula: tanh(x) = (1 - exp(-2x))/(1 + exp(-2x))
- Output range: (-1, 1) - approaches -1 as x → -∞ and approaches 1 as x → +∞
- Shows point symmetry about the origin

**Why other options are incorrect:**
- **A)** Has the ranges reversed
- **C)** Tanh does not output in [0, 1] range
- **D)** Sigmoid does not output in [-1, 1] range

**Practical implications:**
- Sigmoid is often used in output layers for binary classification (probability interpretation)
- Tanh can be beneficial in hidden layers due to its zero-centered output

## Related Concepts/Topics
- Activation functions
- Function ranges and domains
- Squashing functions
- Binary classification
- Neural network design

## Estimated Time to Answer
3-4 minutes

## Reference
Section 5.1.2.2: "The sigmoid function transforms those inputs whose values lie in the domain ℝ, to outputs that lie on the interval (0, 1)"
Section 5.1.2.3: "the tanh (hyperbolic tangent) function also squashes its inputs, transforming them into elements on the interval between -1 and 1"