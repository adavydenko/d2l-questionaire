# Question 7: Tanh Function Properties

## Question Details
- **Question Number:** 7
- **Question Type:** Fill-in-the-blank with Multiple Parts
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Understand basic properties and mathematical definition of tanh function
- **Estimated Time:** 4 minutes

## Question Text
Complete the following statements about the tanh (hyperbolic tangent) activation function:

1. **Mathematical definition:** tanh(x) = ____________
2. **Output range:** ____________
3. **Key property:** The function is ____________-centered (unlike sigmoid)
4. **Symmetry:** tanh(-x) = ____________

## Correct Answer
1. **(1 - exp(-2x)) / (1 + exp(-2x))**
2. **(-1, 1)**
3. **zero**
4. **-tanh(x)**

## Detailed Explanation

**1. Mathematical definition:**
```
tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))
```
This can also be written as: tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)

**2. Output range:**
The tanh function outputs values in the range **(-1, 1)**
- As x → ∞: tanh(x) → 1
- As x → -∞: tanh(x) → -1
- Never actually reaches ±1, hence open interval

**3. Zero-centered property:**
Unlike sigmoid (which outputs 0 to 1), tanh is **zero-centered** with outputs ranging from -1 to 1. This means:
- Positive inputs can produce positive outputs
- Negative inputs can produce negative outputs
- The function crosses zero at x = 0

**4. Point symmetry:**
tanh exhibits **point symmetry** about the origin:
**tanh(-x) = -tanh(x)**

This antisymmetric property is advantageous for optimization as it helps with gradient flow.

**Advantages over sigmoid:**
- Zero-centered outputs reduce bias in gradients
- Stronger gradients in the linear region
- Better convergence properties in many scenarios

**Relationship to sigmoid:**
```
tanh(x) = 2 * sigmoid(2x) - 1
```

## Related Concepts
- Activation function properties
- Zero-centered vs non-zero-centered outputs
- Point symmetry
- Hyperbolic functions
- Gradient flow optimization

## References
Section 5.1.2.3: Tanh Function
