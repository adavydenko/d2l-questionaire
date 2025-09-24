# Question 5: Universal Approximation Theorem

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test basic understanding of the universal approximation theorem for MLPs

## Question

According to the universal approximation theorem discussed in the material, which statement is most accurate?

A) A single-hidden-layer MLP can approximate any continuous function, but learning that function is computationally easy  
B) A single-hidden-layer MLP can approximate any continuous function with enough hidden units, but actually learning the function can be very difficult  
C) Only deep networks with many hidden layers can approximate complex functions  
D) MLPs can only approximate linear and simple polynomial functions

## Correct Answer
B) A single-hidden-layer MLP can approximate any continuous function with enough hidden units, but actually learning the function can be very difficult

## Explanation

**Correct Answer (B):**

The universal approximation theorem states that MLPs with even just one hidden layer can theoretically approximate any continuous function to arbitrary accuracy, given:
- Enough hidden units (possibly an absurdly large number)
- The right set of weights

**However, the key insight is:**
- **Theoretical capability ≠ Practical learnability**
- Actually learning (finding) those weights is the hard part
- The number of required hidden units might be impractically large

**Analogy from the material:**
"You might think of your neural network as being a bit like the C programming language. The language, like any other modern language, is capable of expressing any computable program. But actually coming up with a program that meets your specifications is the hard part."

**Why other options are incorrect:**
- **A)** Incorrect - learning is computationally hard, not easy
- **C)** Incorrect - even single hidden layer networks have universal approximation capability
- **D)** Incorrect - MLPs can approximate much more complex functions than just linear/polynomial

**Practical implications:**
- Deeper networks are often more efficient (fewer parameters needed)
- Kernel methods might be more effective for some problems
- The theorem provides theoretical foundation but doesn't guarantee practical success

## Related Concepts/Topics
- Universal approximation theorem
- Function approximation
- Computational complexity
- Network depth vs width
- Kernel methods
- Theoretical vs practical machine learning

## Estimated Time to Answer
4-5 minutes

## Reference
Section 5.1.1.4: "even with a single-hidden-layer network, given enough nodes (possibly absurdly many), and the right set of weights, we can model any function. Actually learning that function is the hard part, though."