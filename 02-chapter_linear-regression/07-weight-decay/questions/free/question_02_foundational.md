# Question 2: Squared L2 Norm Understanding

**Question Type**: Fill-in-the-blank  
**Difficulty Level**: Easy  
**Learning Objective**: Test knowledge of the squared L2 norm mathematical definition

## Question Text

The **squared** L2 norm of a weight vector w = [w₁, w₂, w₃] is defined as:

‖w‖² = _________

(Note: ‖w‖² denotes the square of the L2 norm, not the L2 norm itself.)

A) |w₁| + |w₂| + |w₃|  
B) w₁² + w₂² + w₃²  
C) max(w₁, w₂, w₃)  
D) √(w₁² + w₂² + w₃²)

## Correct Answer
**B) w₁² + w₂² + w₃²**

## Answer Explanations

**Correct (B)**: The squared L2 norm (‖w‖²) is the sum of the squares of all components in the weight vector. This is the form typically used in weight decay because it's computationally convenient and makes derivatives simpler.

**Incorrect Options**:
- **A)** This represents the L1 norm (Manhattan distance), not the L2 norm
- **C)** This represents the L∞ (infinity) norm
- **D)** This is the L2 norm ‖w‖ (the square root of the sum of squares). The question specifically asks for ‖w‖² (the squared L2 norm), which is option B

## Mathematical Context

In the context of weight decay, we use ‖w‖² rather than ‖w‖ because:
1. It eliminates the square root, making derivatives simpler
2. It still achieves the goal of penalizing large weights
3. The optimization behavior is similar but computationally more efficient

## Estimated Time
2 minutes

## Related Concepts
- Vector norms
- L1 vs L2 regularization
- Mathematical optimization
- Regularization penalty terms