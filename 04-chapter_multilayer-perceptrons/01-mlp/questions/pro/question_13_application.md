# Question 13: Activation Function Derivative Application

## Question Details
- **Question Number:** 13
- **Question Type:** Mathematical Application
- **Difficulty Level:** Medium (Application)
- **Learning Objective:** Apply knowledge of activation function derivatives to solve gradient computation problems
- **Estimated Time:** 7 minutes

## Question Text
During backpropagation in an MLP, you need to compute gradients through different activation functions. Given the following scenarios, calculate the local gradients:

**Scenario A:** A ReLU neuron receives input x = 3.5
**Scenario B:** A ReLU neuron receives input x = -2.1
**Scenario C:** A sigmoid neuron has output σ(x) = 0.8
**Scenario D:** A tanh neuron has output tanh(x) = 0.6

**Calculate:**
1. The activation output for scenarios A and B
2. The local gradient (derivative) for each scenario
3. If the gradient flowing back from the next layer is 0.5, what is the gradient passed to the previous layer in each case?

## Correct Answer

**1. Activation outputs:**
- **Scenario A:** ReLU(3.5) = max(3.5, 0) = **3.5**
- **Scenario B:** ReLU(-2.1) = max(-2.1, 0) = **0**
- **Scenario C:** Given sigmoid output = **0.8**
- **Scenario D:** Given tanh output = **0.6**

**2. Local gradients (derivatives):**
- **Scenario A:** ReLU'(3.5) = 1 (since 3.5 > 0)
- **Scenario B:** ReLU'(-2.1) = 0 (since -2.1 ≤ 0)
- **Scenario C:** σ'(x) = σ(x)(1 - σ(x)) = 0.8 × (1 - 0.8) = 0.8 × 0.2 = **0.16**
- **Scenario D:** tanh'(x) = 1 - tanh²(x) = 1 - (0.6)² = 1 - 0.36 = **0.64**

**3. Gradients passed to previous layer:**
(Backward gradient = incoming gradient × local gradient)
- **Scenario A:** 0.5 × 1 = **0.5**
- **Scenario B:** 0.5 × 0 = **0**
- **Scenario C:** 0.5 × 0.16 = **0.08**
- **Scenario D:** 0.5 × 0.64 = **0.32**

## Detailed Explanation

**Gradient computation principles:**

In backpropagation, the gradient passed to the previous layer equals:
**Gradient_out = Gradient_in × Local_Derivative**

**Activation function derivatives:**

**ReLU function:**
- Function: ReLU(x) = max(x, 0)
- Derivative: ReLU'(x) = 1 if x > 0, else 0
- **Key insight:** Gradient flows through unchanged for positive inputs, blocked for negative inputs

**Sigmoid function:**
- Function: σ(x) = 1/(1 + exp(-x))
- Derivative: σ'(x) = σ(x)(1 - σ(x))
- **Computational advantage:** Can compute derivative from output value directly
- **Range:** Derivative ranges from 0 to 0.25 (maximum at σ(x) = 0.5)

**Tanh function:**
- Function: tanh(x) = (1 - exp(-2x))/(1 + exp(-2x))
- Derivative: tanh'(x) = 1 - tanh²(x)
- **Computational advantage:** Can compute derivative from output value directly
- **Range:** Derivative ranges from 0 to 1 (maximum at tanh(x) = 0)

**Analysis of results:**

**Scenario A (ReLU, positive):**
- Full gradient preservation (multiplier = 1)
- Enables strong learning signals

**Scenario B (ReLU, negative):**
- Complete gradient blocking (multiplier = 0)
- Neuron becomes "dead" - no learning occurs

**Scenario C (Sigmoid):**
- Significant gradient attenuation (0.5 → 0.08)
- Could contribute to vanishing gradients in deep networks

**Scenario D (Tanh):**
- Moderate gradient attenuation (0.5 → 0.32)
- Better gradient preservation than sigmoid

**Practical implications:**
- **ReLU:** Fast convergence for active neurons, risk of dead neurons
- **Sigmoid:** Risk of vanishing gradients, especially in deep networks
- **Tanh:** Better than sigmoid but still can cause gradient issues

## Related Concepts
- Backpropagation algorithm
- Chain rule application
- Gradient flow
- Dead neurons problem
- Vanishing gradient problem

## References
Section 5.1.2 (Activation Functions)