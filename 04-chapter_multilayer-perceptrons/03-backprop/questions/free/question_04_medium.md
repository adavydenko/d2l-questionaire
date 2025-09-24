# Question 4: Gradient Calculation Analysis

## Question Details
- **Question Number**: 4
- **Question Type**: Short Answer Problem
- **Difficulty Level**: Medium
- **Learning Objective**: Test ability to apply chain rule to calculate specific gradients in backpropagation
- **Estimated Time**: 8 minutes
- **Related Concepts**: Chain rule application, gradient computation, backpropagation mechanics

## Question Text
Consider a simple neural network with one hidden layer as described in the material. Given:
- Input: **x** ∈ ℝᵈ
- Hidden layer weights: **W**⁽¹⁾ ∈ ℝʰˣᵈ
- Output layer weights: **W**⁽²⁾ ∈ ℝᵍˣʰ
- Loss function: L
- Regularization parameter: λ

**Part A**: Write the mathematical expression for ∂J/∂**W**⁽²⁾ using the chain rule.

**Part B**: Explain why we need to store the hidden layer output **h** during forward propagation for the backpropagation step.

**Part C**: If the hidden layer has 128 neurons and the output layer has 10 neurons, what are the dimensions of ∂J/∂**W**⁽²⁾?

## Expected Answer

### Part A:
∂J/∂**W**⁽²⁾ = ∂J/∂**o** **h**ᵀ + λ**W**⁽²⁾

This comes from applying the chain rule to both the loss term and regularization term:
- Loss component: ∂J/∂**o** × ∂**o**/∂**W**⁽²⁾ = ∂J/∂**o** **h**ᵀ
- Regularization component: ∂s/∂**W**⁽²⁾ = λ**W**⁽²⁾

### Part B:
We need to store **h** during forward propagation because:
1. The gradient ∂J/∂**W**⁽²⁾ requires **h**ᵀ (as shown in the formula above)
2. Backpropagation reuses stored intermediate values to avoid duplicate calculations
3. Without storing **h**, we would need to recalculate it during backpropagation, which is computationally inefficient
4. This storage requirement is one reason why training requires more memory than inference

### Part C:
∂J/∂**W**⁽²⁾ ∈ ℝ¹⁰ˣ¹²⁸

This matches the dimensions of **W**⁽²⁾, which is q×h = 10×128.

## Detailed Explanation

### Key Learning Points:
1. **Chain Rule Application**: Students must understand how to decompose gradient calculations using the chain rule
2. **Memory Requirements**: Understanding why intermediate values must be stored during forward propagation
3. **Dimensional Analysis**: Gradients have the same dimensions as their corresponding parameters
4. **Regularization Integration**: How regularization terms contribute to the final gradient

### Common Mistakes:
- Forgetting the regularization term in the gradient calculation
- Incorrect matrix dimensions in the chain rule application
- Not understanding the relationship between forward and backward propagation storage requirements

### Reference to Material:
Equation 5.3.11 and Section 5.3.4 on the interdependence of forward and backward propagation.
