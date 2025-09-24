# Question 6: Activation Function Necessity

## Question Details
- **Question Number:** 6
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Understand why activation functions are essential in MLPs
- **Estimated Time:** 3 minutes

## Question Text
What happens if you stack multiple linear layers WITHOUT activation functions in a neural network?

**A)** The network becomes more expressive and can learn complex patterns
**B)** Each layer contributes independently to the final output
**C)** The entire network collapses to an equivalent single linear layer
**D)** The network becomes impossible to train

## Correct Answer
**C) The entire network collapses to an equivalent single linear layer**

## Detailed Explanation

**Correct Answer (C):** Without activation functions, multiple linear transformations compose into a single linear transformation.

**Mathematical proof:**
Consider a two-layer network without activations:
```
H = XW₁ + b₁
O = HW₂ + b₂
```

Substituting the first equation into the second:
```
O = (XW₁ + b₁)W₂ + b₂
O = XW₁W₂ + b₁W₂ + b₂
O = XW + b
```

Where W = W₁W₂ and b = b₁W₂ + b₂

**Key insight:** The composition of linear functions is still linear!

**Why other options are incorrect:**
- **A)** Without non-linearity, the network loses expressiveness
- **B)** The layers don't contribute independently; they collapse mathematically
- **D)** The network can be trained, but it's equivalent to a much simpler linear model

**Implications:**
- **Non-linearity is essential:** Activation functions prevent this collapse
- **Depth becomes meaningless:** Without activations, depth provides no additional modeling power
- **Wasted parameters:** Multiple layers use more parameters than needed for the same linear function

## Related Concepts
- Linear transformations
- Function composition
- Non-linear activation functions
- Network expressiveness
- Matrix multiplication properties

## References
Section 5.1.1.3: From Linear to Nonlinear