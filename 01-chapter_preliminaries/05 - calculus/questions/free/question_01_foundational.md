# Question 1: Foundational - Definition of Derivative

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of the formal definition of a derivative  
**Estimated Time:** 3 minutes

## Question:
Which of the following correctly represents the formal definition of a derivative f'(x)?

A) $f'(x) = \frac{f(x+h) - f(x)}{h}$

B) $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$

C) $f'(x) = \lim_{h \to \infty} \frac{f(x+h) - f(x)}{h}$

D) $f'(x) = \frac{f(x) - f(x-h)}{h}$

## Correct Answer:
**B) $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$**

## Detailed Explanation:

**Correct Answer (B):** This is the precise mathematical definition of a derivative. The limit as h approaches 0 is crucial because it captures the instantaneous rate of change at a specific point. The derivative represents the slope of the tangent line at point x.

**Incorrect Answers:**
- **A)** Missing the limit operation. This would just be the slope of a secant line for a specific h value, not the instantaneous rate of change.
- **C)** The limit goes to infinity instead of zero, which would not give us the instantaneous rate of change.
- **D)** Uses backward difference instead of forward difference, and also missing the limit operation.

## Related Concepts:
- Limits and continuity
- Rate of change
- Tangent lines
- Applications to optimization in machine learning

## Reference Material:
This definition is fundamental to understanding how derivatives measure the rate at which loss functions change with respect to model parameters in deep learning optimization.