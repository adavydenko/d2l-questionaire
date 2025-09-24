# Question 3: Weight Decay Mathematical Form

## Question Details
- **Question Number:** 3
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Learning Objective:** Test recognition of the mathematical formulation of weight decay
- **Estimated Time:** 3 minutes

## Question

Given an original loss function L(w,b), which of the following represents the correct objective function when weight decay is applied?

A) L(w,b) - (λ/2)||w||²  
B) L(w,b) + (λ/2)||w||²  
C) L(w,b) × (λ/2)||w||²  
D) L(w,b) + λ||w||  

## Answer

**Correct Answer:** B

## Detailed Explanation

**Correct Answer (B):** The objective function with weight decay is L(w,b) + (λ/2)||w||², where:
- L(w,b) is the original prediction loss
- (λ/2)||w||² is the ℓ₂ penalty term
- The penalty is **added** to increase the total loss when weights are large
- The factor 1/2 is included for computational convenience (simplifies derivatives)
- ||w||² represents the squared ℓ₂ norm of the weight vector

**Why other answers are incorrect:**
- **A)** Uses subtraction instead of addition. Subtracting the penalty would encourage larger weights, which is opposite to the goal of weight decay.
- **C)** Uses multiplication instead of addition. This would scale the entire loss rather than adding a penalty term.
- **D)** Uses ℓ₁ norm (||w||) instead of ℓ₂ norm (||w||²). While ℓ₁ regularization exists (Lasso), the question specifically asks about weight decay, which refers to ℓ₂ regularization.

## Related Concepts/Topics
- ℓ₂ norm (Euclidean norm)
- ℓ₁ vs ℓ₂ regularization
- Loss function modification
- Penalty terms
- Ridge regression

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay