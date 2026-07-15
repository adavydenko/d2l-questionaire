# Question 5: Application - Computing Specific Derivatives

**Question Type:** Short Answer (Calculation)  
**Difficulty Level:** Medium  
**Learning Objective:** Apply differentiation rules to compute derivatives of composite functions  
**Estimated Time:** 8 minutes

## Question:
Consider the function $f(x) = 3x^2 - 4x$.

**Part A:** Calculate $f'(x)$ using the differentiation rules.

**Part B:** Evaluate $f'(1)$ and verify it matches the following numerical limit approximation (obtained by computing $\frac{f(1+h) - f(1)}{h}$ for decreasing values of $h$):

| $h$ | Numerical approximation |
|-----|------------------------|
| 0.1 | 2.30000 |
| 0.01 | 2.03000 |
| 0.001 | 2.00300 |

**Part C:** Find the equation of the tangent line to $f(x)$ at the point $x = 1$.

## Correct Answers:

**Part A:** $f'(x) = 6x - 4$

**Part B:** $f'(1) = 6(1) - 4 = 2$

**Part C:** $y = 2x - 3$

## Detailed Explanation:

**Part A Solution:**
Using the power rule and constant multiple rule:
- $\frac{d}{dx}[3x^2] = 3 \cdot 2x^{2-1} = 6x$
- $\frac{d}{dx}[-4x] = -4 \cdot 1x^{1-1} = -4$
- Therefore: $f'(x) = 6x - 4$

**Part B Solution:**
Substituting $x = 1$:
$f'(1) = 6(1) - 4 = 2$

This matches the numerical limit computation shown in the table above:
- h = 0.1 → 2.30000
- h = 0.01 → 2.03000
- h = 0.001 → 2.00300
- As h → 0, the limit approaches 2.00000

**Part C Solution:**
For the tangent line at $x = 1$:
- Point: $(1, f(1)) = (1, 3(1)^2 - 4(1)) = (1, -1)$
- Slope: $f'(1) = 2$
- Tangent line: $y - (-1) = 2(x - 1)$
- Simplified: $y = 2x - 3$

## Related Concepts:
- Power rule and linearity of derivatives
- Tangent line geometry
- Numerical vs analytical differentiation
- Applications to finding optimal points in loss functions

## Reference Material:
This question demonstrates how analytical derivatives provide exact results compared to numerical finite-difference approximations.