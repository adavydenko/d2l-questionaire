# Question 5: Universal Approximation Theorem

## Question Details
- **Question Number:** 5
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Understand the basic statement of the Universal Approximation Theorem
- **Estimated Time:** 4 minutes

## Question Text
According to the Universal Approximation Theorem, what can a single hidden layer MLP theoretically achieve?

**A)** It can learn any function exactly with finite neurons
**B)** It can approximate any continuous function to arbitrary accuracy with sufficient neurons
**C)** It can only approximate linear functions
**D)** It guarantees fast learning of any function

## Correct Answer
**B) It can approximate any continuous function to arbitrary accuracy with sufficient neurons**

## Detailed Explanation

**Correct Answer (B):** The Universal Approximation Theorem (Cybenko, 1989; Hornik, 1991) states that an MLP with a single hidden layer can approximate any continuous function to arbitrary accuracy, provided it has:
- Sufficient number of hidden units
- Appropriate weights
- Non-linear activation functions

**Key points about the theorem:**
- **Existence guarantee:** The theorem proves that such an approximation exists
- **No learning guarantee:** It says nothing about how to find these weights
- **Accuracy trade-off:** Better approximation may require more neurons
- **Continuous functions only:** Applies to continuous functions on compact sets

**Why other options are incorrect:**
- **A)** "Exactly" is too strong; the theorem guarantees approximation, not exact representation
- **C)** MLPs can approximate much more than linear functions - that's their power
- **D)** The theorem makes no guarantees about learning speed or efficiency

**Practical implications:**
- **Theoretical foundation:** Provides confidence that MLPs are powerful enough
- **Modern practice:** Deeper networks often approximate functions more efficiently than wider single-layer networks
- **Learning challenge:** Finding the optimal weights remains the core challenge in practice

## Related Concepts
- Universal approximation
- Function approximation
- Network capacity
- Width vs depth trade-offs
- Learning vs representation

## References
Section 5.1.1.4: Universal Approximators